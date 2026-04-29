from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .constants import CHANNELS_ABLATION_6CH, CHANNELS_MAIN_5CH


@dataclass
class SplitBundle:
    X: np.ndarray
    Y: np.ndarray
    origins: np.ndarray
    sample_metadata: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass
class CausalDatasetBundle:
    root: Path
    variant: str
    train: SplitBundle
    val: SplitBundle
    test: SplitBundle
    dates: pd.DatetimeIndex
    channels: list[str]
    normalization_stats: dict[str, float]
    split_config: dict[str, Any]
    descriptor_stats: dict[str, Any]
    sanity_checks: dict[str, Any]
    grid_x: np.ndarray
    grid_y: np.ndarray
    raw_disp_maps: np.ndarray | None = None
    tile_labels: list[str] | None = None

    @property
    def T_in(self) -> int:
        return int(self.split_config["config"]["T_in"])

    @property
    def T_out(self) -> int:
        return int(self.split_config["config"]["T_out"])

    @property
    def image_size(self) -> tuple[int, int]:
        return int(self.grid_x.shape[0]), int(self.grid_x.shape[1])

    def get_split(self, name: str) -> SplitBundle:
        return getattr(self, name)

    def inverse_transform_disp(self, array: np.ndarray) -> np.ndarray:
        mu = float(self.normalization_stats["mu_disp"])
        std = float(self.normalization_stats["std_disp"])
        return array * std + mu

    def hist_indices_for_origins(self, origins: np.ndarray) -> np.ndarray:
        offsets = np.arange(-self.T_in + 1, 1, dtype=np.int64)
        return origins[:, None] + offsets[None, :]

    def future_indices_for_origins(self, origins: np.ndarray) -> np.ndarray:
        offsets = np.arange(1, self.T_out + 1, dtype=np.int64)
        return origins[:, None] + offsets[None, :]

    @property
    def fractional_years(self) -> np.ndarray:
        years = self.dates.year.to_numpy(dtype=np.int64)
        year_start = pd.to_datetime(years.astype(str) + "-01-01")
        next_year_start = pd.to_datetime((years + 1).astype(str) + "-01-01")
        elapsed = (self.dates.asi8 - year_start.asi8).astype(np.float64)
        total = (next_year_start.asi8 - year_start.asi8).astype(np.float64)
        return years.astype(np.float64) + (elapsed / total)

    def build_time_metadata(self, origins: np.ndarray) -> dict[str, np.ndarray]:
        hist_idx = self.hist_indices_for_origins(origins)
        fut_idx = self.future_indices_for_origins(origins)
        fractional_years = self.fractional_years.astype(np.float32)
        return {
            "hist_times": fractional_years[hist_idx].astype(np.float32),
            "fut_times": fractional_years[fut_idx].astype(np.float32),
        }

    def normalized_disp_maps(self) -> np.ndarray:
        if self.raw_disp_maps is None:
            raise ValueError("raw_disp_maps were not loaded for this dataset bundle")
        mu = float(self.normalization_stats["mu_disp"])
        std = float(self.normalization_stats["std_disp"])
        return ((self.raw_disp_maps - mu) / std).astype(np.float32)


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _load_split(root: Path, variant: str, split_name: str) -> SplitBundle:
    split_dir = root / variant
    X = np.load(split_dir / f"X_{split_name}.npy", mmap_mode="r")
    Y = np.load(split_dir / f"Y_{split_name}.npy", mmap_mode="r")
    origins_path = split_dir / f"origins_{split_name}.npy"
    if origins_path.exists():
        origins = np.load(origins_path)
    else:
        origins = np.load(root / "metadata" / f"forecast_origins_{split_name}.npy")
    sample_metadata: dict[str, np.ndarray] = {}
    meta_path = split_dir / f"meta_{split_name}.npz"
    if meta_path.exists():
        with np.load(meta_path) as meta_npz:
            sample_metadata = {key: meta_npz[key] for key in meta_npz.files}
    aux_target_path = split_dir / f"Yaux_{split_name}.npy"
    if aux_target_path.exists():
        sample_metadata["aux_target"] = np.load(aux_target_path, mmap_mode="r")
    return SplitBundle(
        X=X.astype(np.float32),
        Y=Y.astype(np.float32),
        origins=origins.astype(np.int64),
        sample_metadata=sample_metadata,
    )


def load_causal_dataset(
    root: Path,
    variant: str = "main_5ch",
    load_raw_disp_maps: bool = False,
) -> CausalDatasetBundle:
    dataset_root = Path(root).resolve()
    metadata_dir = dataset_root / "metadata"

    dates = pd.DatetimeIndex(np.load(metadata_dir / "dates.npy"))
    channels_json = _read_json(metadata_dir / "channels.json")
    normalization_stats = _read_json(metadata_dir / "normalization_stats.json")
    split_config = _read_json(metadata_dir / "split_config.json")
    descriptor_stats = _read_json(metadata_dir / "descriptor_stats.json")
    sanity_checks = _read_json(metadata_dir / "sanity_checks.json")
    grid_x = np.load(metadata_dir / "grid_x.npy")
    grid_y = np.load(metadata_dir / "grid_y.npy")

    raw_disp_maps = None
    if load_raw_disp_maps:
        raw_disp_maps = np.load(dataset_root / "grids" / "disp_maps.npy").astype(np.float32)

    if variant in channels_json:
        channels = list(channels_json[variant])
    elif variant == "main_5ch":
        channels = CHANNELS_MAIN_5CH
    elif variant == "ablation_seasonality_6ch":
        channels = CHANNELS_ABLATION_6CH
    else:
        raise ValueError(f"Unsupported dataset variant: {variant}")

    tile_labels = None
    tile_labels_path = metadata_dir / "tile_labels.json"
    if tile_labels_path.exists():
        tile_labels = list(_read_json(tile_labels_path))

    return CausalDatasetBundle(
        root=dataset_root,
        variant=variant,
        train=_load_split(dataset_root, variant, "train"),
        val=_load_split(dataset_root, variant, "val"),
        test=_load_split(dataset_root, variant, "test"),
        dates=dates,
        channels=channels,
        normalization_stats=normalization_stats,
        split_config=split_config,
        descriptor_stats=descriptor_stats,
        sanity_checks=sanity_checks,
        grid_x=grid_x.astype(np.float32),
        grid_y=grid_y.astype(np.float32),
        raw_disp_maps=raw_disp_maps,
        tile_labels=tile_labels,
    )
