from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.interpolate import griddata
from scipy.spatial import Delaunay, QhullError, cKDTree


CHANNELS_MAIN_5CH = [
    "disp",
    "velocity",
    "acceleration",
    "day_sin",
    "day_cos",
]

CHANNELS_ABLATION_6CH = [
    "disp",
    "velocity",
    "acceleration",
    "seasonality",
    "day_sin",
    "day_cos",
]


def default_config(project_root: Path) -> dict[str, Any]:
    return {
        "csv_path": project_root / "data" / "raw" / "EGMS_L3_E32N34_100km_U_2018_2022_1.csv",
        "output_dir": project_root / "data" / "processed" / "causal_forecasting_E32N34",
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
        "use_seasonality_ablation": True,
        "date_col_start": 11,
    }


def resolve_config(config: dict[str, Any] | None = None) -> dict[str, Any]:
    project_root = Path(__file__).resolve().parents[1]
    resolved = default_config(project_root)
    if config:
        resolved.update(config)

    resolved["csv_path"] = Path(resolved["csv_path"]).resolve()
    resolved["output_dir"] = Path(resolved["output_dir"]).resolve()
    resolved["target_size"] = tuple(int(x) for x in resolved["target_size"])
    resolved["T_in"] = int(resolved["T_in"])
    resolved["T_out"] = int(resolved["T_out"])
    resolved["train_ratio"] = float(resolved["train_ratio"])
    resolved["val_ratio"] = float(resolved["val_ratio"])
    resolved["test_ratio"] = float(resolved["test_ratio"])
    resolved["interp_method"] = str(resolved["interp_method"]).lower()
    resolved["fill_value"] = float(resolved["fill_value"])
    resolved["norm_eps"] = float(resolved["norm_eps"])
    resolved["ridge_eps"] = float(resolved["ridge_eps"])
    resolved["use_seasonality_ablation"] = bool(resolved["use_seasonality_ablation"])
    resolved["date_col_start"] = int(resolved["date_col_start"])

    ratio_sum = resolved["train_ratio"] + resolved["val_ratio"] + resolved["test_ratio"]
    if not np.isclose(ratio_sum, 1.0, atol=1e-6):
        raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0")
    if resolved["T_in"] <= 0 or resolved["T_out"] <= 0:
        raise ValueError("T_in and T_out must both be positive")
    if resolved["interp_method"] not in {"linear", "nearest"}:
        raise ValueError("interp_method must be 'linear' or 'nearest'")
    return resolved


def parse_dates_from_column_names(columns: list[str]) -> pd.DatetimeIndex:
    try:
        parsed = pd.to_datetime(columns, format="%Y%m%d", errors="raise")
    except (TypeError, ValueError):
        parsed = pd.to_datetime(columns, errors="raise")
    return pd.DatetimeIndex(parsed)


def load_raw_csv(csv_path: Path, date_col_start: int) -> dict[str, Any]:
    header = pd.read_csv(csv_path, nrows=0)
    columns = list(header.columns)
    required_columns = ["easting", "northing"]
    for name in required_columns:
        if name not in columns:
            raise KeyError(f"Missing required column: {name}")

    disp_cols = columns[date_col_start:]
    if not disp_cols:
        raise ValueError("No displacement columns found from date_col_start onward")

    parsed_dates = parse_dates_from_column_names(disp_cols)
    sort_idx = np.argsort(parsed_dates.view("int64"))
    disp_cols_sorted = [disp_cols[i] for i in sort_idx]
    dates_sorted = parsed_dates[sort_idx]

    usecols = required_columns + disp_cols_sorted
    data = pd.read_csv(csv_path, usecols=usecols)
    easting = data["easting"].to_numpy(dtype=np.float32)
    northing = data["northing"].to_numpy(dtype=np.float32)
    all_disp_data = data[disp_cols_sorted].to_numpy(dtype=np.float32)

    return {
        "points": np.stack([easting, northing], axis=1),
        "all_disp_data": all_disp_data,
        "dates": dates_sorted,
        "disp_cols": disp_cols_sorted,
    }


def build_point_time_matrix(raw: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    return raw["points"], raw["all_disp_data"], pd.DatetimeIndex(raw["dates"])


def build_regular_grid(points: np.ndarray, target_size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    easting = points[:, 0]
    northing = points[:, 1]
    grid_x, grid_y = np.mgrid[
        easting.min():easting.max():complex(0, target_size[0]),
        northing.min():northing.max():complex(0, target_size[1]),
    ]
    return grid_x.astype(np.float32), grid_y.astype(np.float32)


def build_rasterizer(
    points: np.ndarray,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    method: str = "linear",
    fill_value: float = 0.0,
) -> dict[str, Any]:
    grid_points = np.column_stack([grid_x.ravel(), grid_y.ravel()]).astype(np.float64)
    rasterizer: dict[str, Any] = {
        "method": method,
        "fill_value": float(fill_value),
        "grid_shape": grid_x.shape,
        "grid_x": grid_x,
        "grid_y": grid_y,
        "points": points,
    }

    if method == "nearest":
        tree = cKDTree(points.astype(np.float64))
        _, nearest_idx = tree.query(grid_points, k=1)
        rasterizer["nearest_idx"] = nearest_idx.astype(np.int64)
        return rasterizer

    try:
        triangulation = Delaunay(points.astype(np.float64))
    except QhullError:
        rasterizer["method"] = "griddata_fallback"
        return rasterizer

    simplices = triangulation.find_simplex(grid_points)
    valid_mask = simplices >= 0
    vertices = triangulation.simplices[simplices[valid_mask]].astype(np.int64)
    transforms = triangulation.transform[simplices[valid_mask], :2]
    deltas = grid_points[valid_mask] - triangulation.transform[simplices[valid_mask], 2]
    barycentric = np.einsum("mij,mj->mi", transforms, deltas)
    weights = np.concatenate(
        [barycentric, 1.0 - barycentric.sum(axis=1, keepdims=True)],
        axis=1,
    ).astype(np.float32)

    rasterizer["valid_mask"] = valid_mask
    rasterizer["vertices"] = vertices
    rasterizer["weights"] = weights
    return rasterizer


def rasterize_single_values(values: np.ndarray, rasterizer: dict[str, Any]) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    method = rasterizer["method"]
    fill_value = rasterizer["fill_value"]
    grid_shape = rasterizer["grid_shape"]

    if method == "nearest":
        flat = values[rasterizer["nearest_idx"]]
        return flat.reshape(grid_shape).astype(np.float32)

    if method == "linear":
        flat = np.full(np.prod(grid_shape), fill_value, dtype=np.float32)
        valid_mask = rasterizer["valid_mask"]
        vertices = rasterizer["vertices"]
        weights = rasterizer["weights"]
        flat[valid_mask] = (values[vertices] * weights).sum(axis=1)
        return flat.reshape(grid_shape).astype(np.float32)

    grid = griddata(
        rasterizer["points"],
        values,
        (rasterizer["grid_x"], rasterizer["grid_y"]),
        method="linear",
    )
    return np.nan_to_num(grid, nan=fill_value).astype(np.float32)


def rasterize_many_values(values_matrix: np.ndarray, rasterizer: dict[str, Any]) -> np.ndarray:
    values_matrix = np.asarray(values_matrix, dtype=np.float32)
    if values_matrix.ndim != 2:
        raise ValueError("values_matrix must have shape [N_points, T]")

    method = rasterizer["method"]
    fill_value = rasterizer["fill_value"]
    height, width = rasterizer["grid_shape"]

    if method == "nearest":
        sampled = values_matrix[rasterizer["nearest_idx"]]
        return sampled.transpose(1, 0).reshape(values_matrix.shape[1], height, width).astype(np.float32)

    if method == "linear":
        flat = np.full((values_matrix.shape[1], height * width), fill_value, dtype=np.float32)
        valid_mask = rasterizer["valid_mask"]
        vertices = rasterizer["vertices"]
        weights = rasterizer["weights"]
        gathered = values_matrix[vertices]
        interpolated = (gathered * weights[..., None]).sum(axis=1)
        flat[:, valid_mask] = interpolated.T
        return flat.reshape(values_matrix.shape[1], height, width).astype(np.float32)

    maps = []
    for step in range(values_matrix.shape[1]):
        grid = griddata(
            rasterizer["points"],
            values_matrix[:, step],
            (rasterizer["grid_x"], rasterizer["grid_y"]),
            method="linear",
        )
        maps.append(np.nan_to_num(grid, nan=fill_value).astype(np.float32))
    return np.stack(maps, axis=0)


def rasterize_all_displacement(all_disp_data: np.ndarray, rasterizer: dict[str, Any]) -> np.ndarray:
    return rasterize_many_values(all_disp_data, rasterizer)


def build_time_features(dates: pd.DatetimeIndex) -> np.ndarray:
    day_of_year = dates.dayofyear.to_numpy(dtype=np.float32)
    day_sin = np.sin(2.0 * np.pi * day_of_year / 365.25).astype(np.float32)
    day_cos = np.cos(2.0 * np.pi * day_of_year / 365.25).astype(np.float32)
    return np.stack([day_sin, day_cos], axis=1)


def build_time_splits(
    T: int,
    T_in: int,
    T_out: int,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
) -> dict[str, np.ndarray | int]:
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0, atol=1e-6):
        raise ValueError("Split ratios must sum to 1.0")

    T_tr = int(T * train_ratio)
    T_val_end = int(T * (train_ratio + val_ratio))
    if T_tr <= 0 or T_val_end <= T_tr or T_val_end >= T:
        raise ValueError("Chronological split produced an empty partition")

    I_tr = np.arange(0, T_tr, dtype=np.int64)
    I_val = np.arange(T_tr, T_val_end, dtype=np.int64)
    I_te = np.arange(T_val_end, T, dtype=np.int64)

    def valid_origins(index_set: np.ndarray) -> np.ndarray:
        if len(index_set) == 0:
            return np.array([], dtype=np.int64)
        lo = index_set[0] + T_in - 1
        hi = index_set[-1] - T_out
        if hi < lo:
            return np.array([], dtype=np.int64)
        return np.arange(lo, hi + 1, dtype=np.int64)

    return {
        "I_tr": I_tr,
        "I_val": I_val,
        "I_te": I_te,
        "origins_train": valid_origins(I_tr),
        "origins_val": valid_origins(I_val),
        "origins_test": valid_origins(I_te),
        "train_end_idx": int(T_tr - 1),
        "val_end_idx": int(T_val_end - 1),
    }


def fit_disp_normalization(maps_disp: np.ndarray, I_tr: np.ndarray, norm_eps: float = 1e-6) -> tuple[float, float]:
    train_maps = maps_disp[I_tr]
    mu = float(train_maps.mean(dtype=np.float64))
    std = float(train_maps.std(dtype=np.float64))
    return np.float32(mu).item(), np.float32(max(std, norm_eps)).item()


def normalize_array(x: np.ndarray, mu: float, std: float, norm_eps: float = 1e-6) -> np.ndarray:
    return ((x - mu) / (std + norm_eps)).astype(np.float32)


def convert_dates_to_fractional_years(dates: pd.DatetimeIndex) -> np.ndarray:
    dates = pd.DatetimeIndex(dates)
    years = dates.year.to_numpy(dtype=np.int64)
    year_start = pd.to_datetime(years.astype(str) + "-01-01")
    next_year_start = pd.to_datetime((years + 1).astype(str) + "-01-01")
    elapsed = (dates.asi8 - year_start.asi8).astype(np.float64)
    total = (next_year_start.asi8 - year_start.asi8).astype(np.float64)
    return years.astype(np.float64) + (elapsed / total)


def compute_causal_descriptors_for_origin(
    all_disp_data: np.ndarray,
    dates: pd.DatetimeIndex,
    r: int,
    T_in: int,
    use_seasonality: bool = False,
    ridge_eps: float = 1e-6,
) -> dict[str, np.ndarray]:
    hist_idx = np.arange(r - T_in + 1, r + 1, dtype=np.int64)
    Y_hist = all_disp_data[:, hist_idx]

    t_hist = convert_dates_to_fractional_years(dates[hist_idx])
    xi = (t_hist - t_hist[-1]).astype(np.float64)
    X_poly = np.stack([np.ones_like(xi), xi, xi ** 2], axis=1)

    coeffs = np.linalg.solve(
        X_poly.T @ X_poly + ridge_eps * np.eye(3, dtype=np.float64),
        X_poly.T @ Y_hist.T,
    )
    beta0 = coeffs[0]
    beta1 = coeffs[1]
    beta2 = coeffs[2]

    result = {
        "velocity": beta1.astype(np.float32),
        "acceleration": (2.0 * beta2).astype(np.float32),
    }

    if use_seasonality:
        trend = X_poly @ coeffs
        residual = Y_hist.T - trend
        omega = 2.0 * np.pi
        season_basis = np.stack(
            [np.sin(omega * t_hist), np.cos(omega * t_hist)],
            axis=1,
        )
        gamma = np.linalg.solve(
            season_basis.T @ season_basis + ridge_eps * np.eye(2, dtype=np.float64),
            season_basis.T @ residual,
        )
        result["seasonality"] = np.sqrt(gamma[0] ** 2 + gamma[1] ** 2).astype(np.float32)

    return result


def rasterize_descriptor_maps(
    desc_dict: dict[str, np.ndarray],
    rasterizer: dict[str, Any],
) -> dict[str, np.ndarray]:
    return {key: rasterize_single_values(values, rasterizer) for key, values in desc_dict.items()}


def get_or_compute_descriptor_grid(
    origin: int,
    all_disp_data: np.ndarray,
    dates: pd.DatetimeIndex,
    T_in: int,
    use_seasonality: bool,
    descriptor_cache: dict[int, dict[str, np.ndarray]],
    rasterizer: dict[str, Any],
    ridge_eps: float = 1e-6,
) -> dict[str, np.ndarray]:
    needed_keys = {"velocity", "acceleration"}
    if use_seasonality:
        needed_keys.add("seasonality")

    cached = descriptor_cache.get(origin)
    if cached is not None and needed_keys.issubset(cached):
        return {key: cached[key] for key in needed_keys}

    desc_point = compute_causal_descriptors_for_origin(
        all_disp_data=all_disp_data,
        dates=dates,
        r=origin,
        T_in=T_in,
        use_seasonality=use_seasonality,
        ridge_eps=ridge_eps,
    )
    desc_grid = rasterize_descriptor_maps(desc_point, rasterizer)

    if cached is None:
        descriptor_cache[origin] = {}
    descriptor_cache[origin].update(desc_grid)
    return {key: descriptor_cache[origin][key] for key in needed_keys}


def collect_train_descriptor_maps(
    origins: np.ndarray,
    all_disp_data: np.ndarray,
    dates: pd.DatetimeIndex,
    T_in: int,
    use_seasonality: bool,
    descriptor_cache: dict[int, dict[str, np.ndarray]],
    rasterizer: dict[str, Any],
    ridge_eps: float = 1e-6,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray] | None]:
    vel_maps = []
    acc_maps = []
    sea_maps = []

    for origin in origins:
        desc_grid = get_or_compute_descriptor_grid(
            origin=int(origin),
            all_disp_data=all_disp_data,
            dates=dates,
            T_in=T_in,
            use_seasonality=use_seasonality,
            descriptor_cache=descriptor_cache,
            rasterizer=rasterizer,
            ridge_eps=ridge_eps,
        )
        vel_maps.append(desc_grid["velocity"])
        acc_maps.append(desc_grid["acceleration"])
        if use_seasonality:
            sea_maps.append(desc_grid["seasonality"])

    if not vel_maps:
        raise ValueError("No valid training origins were available for descriptor normalization")

    train_desc_main = {
        "velocity": np.stack(vel_maps, axis=0).astype(np.float32),
        "acceleration": np.stack(acc_maps, axis=0).astype(np.float32),
    }
    train_desc_sea = None
    if use_seasonality:
        train_desc_sea = {"seasonality": np.stack(sea_maps, axis=0).astype(np.float32)}

    return train_desc_main, train_desc_sea


def fit_descriptor_normalization(
    train_desc_main: dict[str, np.ndarray],
    train_desc_sea: dict[str, np.ndarray] | None = None,
    norm_eps: float = 1e-6,
    use_seasonality: bool = False,
) -> dict[str, dict[str, float]]:
    stats: dict[str, dict[str, float]] = {}
    for key, arr in train_desc_main.items():
        stats[key] = {
            "mu": np.float32(arr.mean(dtype=np.float64)).item(),
            "std": np.float32(max(float(arr.std(dtype=np.float64)), norm_eps)).item(),
        }

    if use_seasonality and train_desc_sea is not None:
        arr = train_desc_sea["seasonality"]
        stats["seasonality"] = {
            "mu": np.float32(arr.mean(dtype=np.float64)).item(),
            "std": np.float32(max(float(arr.std(dtype=np.float64)), norm_eps)).item(),
        }
    return stats


def normalize_descriptor_map(desc_map: np.ndarray, mu: float, std: float, norm_eps: float = 1e-6) -> np.ndarray:
    return ((desc_map - mu) / (std + norm_eps)).astype(np.float32)


def build_samples_for_origins(
    origins: np.ndarray,
    all_disp_data: np.ndarray,
    maps_disp_norm: np.ndarray,
    dates: pd.DatetimeIndex,
    time_features: np.ndarray,
    T_in: int,
    T_out: int,
    desc_stats: dict[str, dict[str, float]],
    use_seasonality: bool,
    descriptor_cache: dict[int, dict[str, np.ndarray]],
    rasterizer: dict[str, Any],
    norm_eps: float = 1e-6,
    ridge_eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    height, width = maps_disp_norm.shape[1:]
    num_channels = len(CHANNELS_ABLATION_6CH if use_seasonality else CHANNELS_MAIN_5CH)

    if len(origins) == 0:
        X = np.empty((0, T_in, num_channels, height, width), dtype=np.float32)
        Y = np.empty((0, T_out, 1, height, width), dtype=np.float32)
        return X, Y

    X_list = []
    Y_list = []

    for origin in origins:
        hist_idx = np.arange(origin - T_in + 1, origin + 1, dtype=np.int64)
        fut_idx = np.arange(origin + 1, origin + T_out + 1, dtype=np.int64)

        desc_grid = get_or_compute_descriptor_grid(
            origin=int(origin),
            all_disp_data=all_disp_data,
            dates=dates,
            T_in=T_in,
            use_seasonality=use_seasonality,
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

        channels = [
            maps_disp_norm[hist_idx],
            velocity_rep,
            acceleration_rep,
        ]

        if use_seasonality:
            seasonality_rep = np.broadcast_to(
                normalize_descriptor_map(
                    desc_grid["seasonality"],
                    desc_stats["seasonality"]["mu"],
                    desc_stats["seasonality"]["std"],
                    norm_eps=norm_eps,
                )[None, :, :],
                (T_in, height, width),
            ).astype(np.float32)
            channels.append(seasonality_rep)

        channels.extend([day_sin, day_cos])
        X_list.append(np.stack(channels, axis=1).astype(np.float32))
        Y_list.append(maps_disp_norm[fut_idx][:, None, :, :].astype(np.float32))

    return np.stack(X_list, axis=0), np.stack(Y_list, axis=0)


def origin_summary(origins: np.ndarray) -> dict[str, int | None]:
    if len(origins) == 0:
        return {"count": 0, "min": None, "max": None}
    return {"count": int(len(origins)), "min": int(origins.min()), "max": int(origins.max())}


def serialize_split_info(config: dict[str, Any], split_info: dict[str, Any]) -> dict[str, Any]:
    return {
        "config": {
            "target_size": list(config["target_size"]),
            "T_in": int(config["T_in"]),
            "T_out": int(config["T_out"]),
            "train_ratio": float(config["train_ratio"]),
            "val_ratio": float(config["val_ratio"]),
            "test_ratio": float(config["test_ratio"]),
            "interp_method": config["interp_method"],
            "fill_value": float(config["fill_value"]),
            "norm_eps": float(config["norm_eps"]),
            "ridge_eps": float(config["ridge_eps"]),
            "use_seasonality_ablation": bool(config["use_seasonality_ablation"]),
            "date_col_start": int(config["date_col_start"]),
        },
        "partitions": {
            "train": {"start": int(split_info["I_tr"][0]), "end": int(split_info["I_tr"][-1]), "length": int(len(split_info["I_tr"]))},
            "val": {"start": int(split_info["I_val"][0]), "end": int(split_info["I_val"][-1]), "length": int(len(split_info["I_val"]))},
            "test": {"start": int(split_info["I_te"][0]), "end": int(split_info["I_te"][-1]), "length": int(len(split_info["I_te"]))},
        },
        "origins": {
            "train": origin_summary(split_info["origins_train"]),
            "val": origin_summary(split_info["origins_val"]),
            "test": origin_summary(split_info["origins_test"]),
        },
    }


def serialize_desc_stats(desc_stats: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    return {key: {"mu": float(value["mu"]), "std": float(value["std"])} for key, value in desc_stats.items()}


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def save_all_outputs(
    config: dict[str, Any],
    dates: pd.DatetimeIndex,
    split_info: dict[str, Any],
    mu_disp: float,
    std_disp: float,
    desc_stats: dict[str, dict[str, float]],
    maps_disp: np.ndarray,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    X_train_main: np.ndarray,
    Y_train: np.ndarray,
    X_val_main: np.ndarray,
    Y_val: np.ndarray,
    X_test_main: np.ndarray,
    Y_test: np.ndarray,
    sanity_checks: dict[str, Any],
    X_train_sea: np.ndarray | None = None,
    X_val_sea: np.ndarray | None = None,
    X_test_sea: np.ndarray | None = None,
) -> None:
    output_root = Path(config["output_dir"]).resolve()
    metadata_dir = output_root / "metadata"
    grids_dir = output_root / "grids"
    main_dir = output_root / "main_5ch"
    ablation_dir = output_root / "ablation_seasonality_6ch"

    for directory in [metadata_dir, grids_dir, main_dir]:
        directory.mkdir(parents=True, exist_ok=True)
    if X_train_sea is not None:
        ablation_dir.mkdir(parents=True, exist_ok=True)

    np.save(metadata_dir / "dates.npy", np.array(dates, dtype="datetime64[ns]"))
    np.save(metadata_dir / "grid_x.npy", grid_x.astype(np.float32))
    np.save(metadata_dir / "grid_y.npy", grid_y.astype(np.float32))
    np.save(metadata_dir / "forecast_origins_train.npy", split_info["origins_train"])
    np.save(metadata_dir / "forecast_origins_val.npy", split_info["origins_val"])
    np.save(metadata_dir / "forecast_origins_test.npy", split_info["origins_test"])

    save_json(metadata_dir / "split_config.json", serialize_split_info(config, split_info))
    save_json(metadata_dir / "normalization_stats.json", {"mu_disp": float(mu_disp), "std_disp": float(std_disp)})
    save_json(metadata_dir / "descriptor_stats.json", serialize_desc_stats(desc_stats))
    save_json(
        metadata_dir / "channels.json",
        {
            "main_5ch": CHANNELS_MAIN_5CH,
            "ablation_seasonality_6ch": CHANNELS_ABLATION_6CH,
        },
    )
    save_json(metadata_dir / "sanity_checks.json", sanity_checks)

    np.save(grids_dir / "disp_maps.npy", maps_disp.astype(np.float32))

    np.save(main_dir / "X_train.npy", X_train_main)
    np.save(main_dir / "Y_train.npy", Y_train)
    np.save(main_dir / "X_val.npy", X_val_main)
    np.save(main_dir / "Y_val.npy", Y_val)
    np.save(main_dir / "X_test.npy", X_test_main)
    np.save(main_dir / "Y_test.npy", Y_test)

    if X_train_sea is not None and X_val_sea is not None and X_test_sea is not None:
        np.save(ablation_dir / "X_train.npy", X_train_sea)
        np.save(ablation_dir / "Y_train.npy", Y_train)
        np.save(ablation_dir / "X_val.npy", X_val_sea)
        np.save(ablation_dir / "Y_val.npy", Y_val)
        np.save(ablation_dir / "X_test.npy", X_test_sea)
        np.save(ablation_dir / "Y_test.npy", Y_test)


def check_origins_within_split(origins: np.ndarray, split_indices: np.ndarray, T_in: int, T_out: int) -> bool:
    if len(origins) == 0:
        return True

    split_start = int(split_indices[0])
    split_end = int(split_indices[-1])
    assert int(origins.max()) + T_out <= split_end

    for origin in origins:
        hist_idx = np.arange(origin - T_in + 1, origin + 1, dtype=np.int64)
        fut_idx = np.arange(origin + 1, origin + T_out + 1, dtype=np.int64)
        assert int(hist_idx.min()) >= split_start
        assert int(fut_idx.max()) <= split_end
    return True


def run_sanity_checks(
    split_info: dict[str, Any],
    T_in: int,
    T_out: int,
    maps_disp: np.ndarray,
    mu_disp: float,
    std_disp: float,
    desc_stats: dict[str, dict[str, float]],
    train_desc_main: dict[str, np.ndarray],
    train_desc_sea: dict[str, np.ndarray] | None,
    X_train_main: np.ndarray,
    Y_train: np.ndarray,
    X_train_sea: np.ndarray | None,
    descriptor_cache: dict[int, dict[str, np.ndarray]],
    dates: pd.DatetimeIndex,
) -> dict[str, Any]:
    check_origins_within_split(split_info["origins_train"], split_info["I_tr"], T_in, T_out)
    check_origins_within_split(split_info["origins_val"], split_info["I_val"], T_in, T_out)
    check_origins_within_split(split_info["origins_test"], split_info["I_te"], T_in, T_out)

    expected_mu = float(maps_disp[split_info["I_tr"]].mean(dtype=np.float64))
    expected_std = float(max(maps_disp[split_info["I_tr"]].std(dtype=np.float64), 1e-6))
    assert np.isclose(mu_disp, expected_mu, atol=1e-6)
    assert np.isclose(std_disp, expected_std, atol=1e-6)

    assert np.isclose(desc_stats["velocity"]["mu"], float(train_desc_main["velocity"].mean(dtype=np.float64)), atol=1e-6)
    assert np.isclose(desc_stats["acceleration"]["mu"], float(train_desc_main["acceleration"].mean(dtype=np.float64)), atol=1e-6)
    if train_desc_sea is not None and "seasonality" in desc_stats:
        assert np.isclose(desc_stats["seasonality"]["mu"], float(train_desc_sea["seasonality"].mean(dtype=np.float64)), atol=1e-6)

    height, width = maps_disp.shape[1:]
    assert X_train_main.shape[1:] == (T_in, len(CHANNELS_MAIN_5CH), height, width)
    assert Y_train.shape[1:] == (T_out, 1, height, width)
    if X_train_sea is not None:
        assert X_train_sea.shape[1:] == (T_in, len(CHANNELS_ABLATION_6CH), height, width)

    descriptor_variability = None
    if len(split_info["origins_train"]) >= 2:
        origin_a = int(split_info["origins_train"][0])
        origin_b = int(split_info["origins_train"][1])
        velocity_changes = not np.allclose(descriptor_cache[origin_a]["velocity"], descriptor_cache[origin_b]["velocity"])
        acceleration_changes = not np.allclose(descriptor_cache[origin_a]["acceleration"], descriptor_cache[origin_b]["acceleration"])
        assert velocity_changes and acceleration_changes
        descriptor_variability = {
            "origin_a": origin_a,
            "origin_b": origin_b,
            "velocity_changes": bool(velocity_changes),
            "acceleration_changes": bool(acceleration_changes),
        }

    origin_for_centering = int(split_info["origins_train"][0])
    hist_idx = np.arange(origin_for_centering - T_in + 1, origin_for_centering + 1, dtype=np.int64)
    xi = convert_dates_to_fractional_years(dates[hist_idx])
    xi = xi - xi[-1]
    assert np.isclose(xi[-1], 0.0, atol=1e-10)
    assert np.all(xi <= 1e-10)

    return {
        "split_bounds_ok": True,
        "window_boundary_ok": True,
        "disp_normalization_train_only": True,
        "descriptor_normalization_train_only": True,
        "main_5ch_shape": list(X_train_main.shape),
        "target_shape": list(Y_train.shape),
        "ablation_6ch_shape": list(X_train_sea.shape) if X_train_sea is not None else None,
        "descriptor_variability": descriptor_variability,
        "time_centering_origin": origin_for_centering,
        "time_centering_last_offset": float(xi[-1]),
    }


def build_causal_forecasting_dataset(config: dict[str, Any] | None = None) -> dict[str, Any]:
    config = resolve_config(config)

    raw = load_raw_csv(config["csv_path"], config["date_col_start"])
    points, all_disp_data, dates = build_point_time_matrix(raw)

    grid_x, grid_y = build_regular_grid(points, config["target_size"])
    rasterizer = build_rasterizer(
        points=points,
        grid_x=grid_x,
        grid_y=grid_y,
        method=config["interp_method"],
        fill_value=config["fill_value"],
    )

    maps_disp = rasterize_all_displacement(all_disp_data=all_disp_data, rasterizer=rasterizer)
    time_features = build_time_features(dates)

    split_info = build_time_splits(
        T=len(dates),
        T_in=config["T_in"],
        T_out=config["T_out"],
        train_ratio=config["train_ratio"],
        val_ratio=config["val_ratio"],
        test_ratio=config["test_ratio"],
    )

    mu_disp, std_disp = fit_disp_normalization(maps_disp, split_info["I_tr"], norm_eps=config["norm_eps"])
    maps_disp_norm = normalize_array(maps_disp, mu_disp, std_disp, norm_eps=config["norm_eps"])

    descriptor_cache: dict[int, dict[str, np.ndarray]] = {}
    train_desc_main, train_desc_sea = collect_train_descriptor_maps(
        origins=split_info["origins_train"],
        all_disp_data=all_disp_data,
        dates=dates,
        T_in=config["T_in"],
        use_seasonality=config["use_seasonality_ablation"],
        descriptor_cache=descriptor_cache,
        rasterizer=rasterizer,
        ridge_eps=config["ridge_eps"],
    )
    desc_stats = fit_descriptor_normalization(
        train_desc_main=train_desc_main,
        train_desc_sea=train_desc_sea,
        norm_eps=config["norm_eps"],
        use_seasonality=config["use_seasonality_ablation"],
    )

    X_train_main, Y_train = build_samples_for_origins(
        origins=split_info["origins_train"],
        all_disp_data=all_disp_data,
        maps_disp_norm=maps_disp_norm,
        dates=dates,
        time_features=time_features,
        T_in=config["T_in"],
        T_out=config["T_out"],
        desc_stats=desc_stats,
        use_seasonality=False,
        descriptor_cache=descriptor_cache,
        rasterizer=rasterizer,
        norm_eps=config["norm_eps"],
        ridge_eps=config["ridge_eps"],
    )
    X_val_main, Y_val = build_samples_for_origins(
        origins=split_info["origins_val"],
        all_disp_data=all_disp_data,
        maps_disp_norm=maps_disp_norm,
        dates=dates,
        time_features=time_features,
        T_in=config["T_in"],
        T_out=config["T_out"],
        desc_stats=desc_stats,
        use_seasonality=False,
        descriptor_cache=descriptor_cache,
        rasterizer=rasterizer,
        norm_eps=config["norm_eps"],
        ridge_eps=config["ridge_eps"],
    )
    X_test_main, Y_test = build_samples_for_origins(
        origins=split_info["origins_test"],
        all_disp_data=all_disp_data,
        maps_disp_norm=maps_disp_norm,
        dates=dates,
        time_features=time_features,
        T_in=config["T_in"],
        T_out=config["T_out"],
        desc_stats=desc_stats,
        use_seasonality=False,
        descriptor_cache=descriptor_cache,
        rasterizer=rasterizer,
        norm_eps=config["norm_eps"],
        ridge_eps=config["ridge_eps"],
    )

    X_train_sea = None
    X_val_sea = None
    X_test_sea = None
    if config["use_seasonality_ablation"]:
        X_train_sea, _ = build_samples_for_origins(
            origins=split_info["origins_train"],
            all_disp_data=all_disp_data,
            maps_disp_norm=maps_disp_norm,
            dates=dates,
            time_features=time_features,
            T_in=config["T_in"],
            T_out=config["T_out"],
            desc_stats=desc_stats,
            use_seasonality=True,
            descriptor_cache=descriptor_cache,
            rasterizer=rasterizer,
            norm_eps=config["norm_eps"],
            ridge_eps=config["ridge_eps"],
        )
        X_val_sea, _ = build_samples_for_origins(
            origins=split_info["origins_val"],
            all_disp_data=all_disp_data,
            maps_disp_norm=maps_disp_norm,
            dates=dates,
            time_features=time_features,
            T_in=config["T_in"],
            T_out=config["T_out"],
            desc_stats=desc_stats,
            use_seasonality=True,
            descriptor_cache=descriptor_cache,
            rasterizer=rasterizer,
            norm_eps=config["norm_eps"],
            ridge_eps=config["ridge_eps"],
        )
        X_test_sea, _ = build_samples_for_origins(
            origins=split_info["origins_test"],
            all_disp_data=all_disp_data,
            maps_disp_norm=maps_disp_norm,
            dates=dates,
            time_features=time_features,
            T_in=config["T_in"],
            T_out=config["T_out"],
            desc_stats=desc_stats,
            use_seasonality=True,
            descriptor_cache=descriptor_cache,
            rasterizer=rasterizer,
            norm_eps=config["norm_eps"],
            ridge_eps=config["ridge_eps"],
        )

    sanity_checks = run_sanity_checks(
        split_info=split_info,
        T_in=config["T_in"],
        T_out=config["T_out"],
        maps_disp=maps_disp,
        mu_disp=mu_disp,
        std_disp=std_disp,
        desc_stats=desc_stats,
        train_desc_main=train_desc_main,
        train_desc_sea=train_desc_sea,
        X_train_main=X_train_main,
        Y_train=Y_train,
        X_train_sea=X_train_sea,
        descriptor_cache=descriptor_cache,
        dates=dates,
    )

    save_all_outputs(
        config=config,
        dates=dates,
        split_info=split_info,
        mu_disp=mu_disp,
        std_disp=std_disp,
        desc_stats=desc_stats,
        maps_disp=maps_disp,
        grid_x=grid_x,
        grid_y=grid_y,
        X_train_main=X_train_main,
        Y_train=Y_train,
        X_val_main=X_val_main,
        Y_val=Y_val,
        X_test_main=X_test_main,
        Y_test=Y_test,
        sanity_checks=sanity_checks,
        X_train_sea=X_train_sea,
        X_val_sea=X_val_sea,
        X_test_sea=X_test_sea,
    )

    return {
        "main_5ch": (X_train_main, Y_train, X_val_main, Y_val, X_test_main, Y_test),
        "ablation_6ch": (X_train_sea, X_val_sea, X_test_sea) if config["use_seasonality_ablation"] else None,
        "split_info": split_info,
        "desc_stats": desc_stats,
        "sanity_checks": sanity_checks,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    project_root = Path(__file__).resolve().parents[1]
    defaults = default_config(project_root)

    parser = argparse.ArgumentParser(description="Build a causal forecasting dataset from the EGMS raw CSV.")
    parser.add_argument("--csv-path", type=Path, default=defaults["csv_path"])
    parser.add_argument("--output-dir", type=Path, default=defaults["output_dir"])
    parser.add_argument("--target-height", type=int, default=defaults["target_size"][0])
    parser.add_argument("--target-width", type=int, default=defaults["target_size"][1])
    parser.add_argument("--t-in", type=int, default=defaults["T_in"])
    parser.add_argument("--t-out", type=int, default=defaults["T_out"])
    parser.add_argument("--train-ratio", type=float, default=defaults["train_ratio"])
    parser.add_argument("--val-ratio", type=float, default=defaults["val_ratio"])
    parser.add_argument("--test-ratio", type=float, default=defaults["test_ratio"])
    parser.add_argument("--interp-method", type=str, default=defaults["interp_method"], choices=["linear", "nearest"])
    parser.add_argument("--fill-value", type=float, default=defaults["fill_value"])
    parser.add_argument("--norm-eps", type=float, default=defaults["norm_eps"])
    parser.add_argument("--ridge-eps", type=float, default=defaults["ridge_eps"])
    parser.add_argument("--date-col-start", type=int, default=defaults["date_col_start"])
    parser.add_argument(
        "--disable-seasonality-ablation",
        action="store_true",
        help="Only generate the main 5-channel dataset.",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    config = {
        "csv_path": args.csv_path,
        "output_dir": args.output_dir,
        "target_size": (args.target_height, args.target_width),
        "T_in": args.t_in,
        "T_out": args.t_out,
        "train_ratio": args.train_ratio,
        "val_ratio": args.val_ratio,
        "test_ratio": args.test_ratio,
        "interp_method": args.interp_method,
        "fill_value": args.fill_value,
        "norm_eps": args.norm_eps,
        "ridge_eps": args.ridge_eps,
        "use_seasonality_ablation": not args.disable_seasonality_ablation,
        "date_col_start": args.date_col_start,
    }

    outputs = build_causal_forecasting_dataset(config)
    resolved = resolve_config(config)
    print(f"Saved dataset to: {resolved['output_dir']}")
    print(f"Train origins: {len(outputs['split_info']['origins_train'])}")
    print(f"Val origins: {len(outputs['split_info']['origins_val'])}")
    print(f"Test origins: {len(outputs['split_info']['origins_test'])}")
    print(f"Main 5ch train shape: {outputs['main_5ch'][0].shape}")
    if outputs["ablation_6ch"] is not None:
        print(f"Ablation 6ch train shape: {outputs['ablation_6ch'][0].shape}")
    print(f"Sanity checks passed: {outputs['sanity_checks']['split_bounds_ok'] and outputs['sanity_checks']['window_boundary_ok']}")


if __name__ == "__main__":
    main()
