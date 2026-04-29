from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from .data import CausalDatasetBundle, SplitBundle


def _fractional_years(dates) -> np.ndarray:
    years = dates.year.to_numpy(dtype=np.int64)
    year_start = np.asarray(np.array([np.datetime64(f"{year}-01-01") for year in years]), dtype="datetime64[ns]")
    next_year_start = np.asarray(np.array([np.datetime64(f"{year + 1}-01-01") for year in years]), dtype="datetime64[ns]")
    elapsed = (dates.to_numpy(dtype="datetime64[ns]") - year_start).astype("timedelta64[ns]").astype(np.float64)
    total = (next_year_start - year_start).astype("timedelta64[ns]").astype(np.float64)
    return years.astype(np.float64) + (elapsed / total)


class RuleBasedBaseline(ABC):
    name: str

    @abstractmethod
    def predict(self, split: SplitBundle, dataset: CausalDatasetBundle) -> np.ndarray:
        raise NotImplementedError


class PersistenceBaseline(RuleBasedBaseline):
    name = "Persistence"

    def predict(self, split: SplitBundle, dataset: CausalDatasetBundle) -> np.ndarray:
        del dataset
        last_disp = split.X[:, -1:, 0:1, :, :]
        return np.repeat(last_disp, split.Y.shape[1], axis=1).astype(np.float32)


class LinearExtrapolationBaseline(RuleBasedBaseline):
    name = "Linear Extrapolation"

    def predict(self, split: SplitBundle, dataset: CausalDatasetBundle) -> np.ndarray:
        disp_hist = split.X[:, :, 0, :, :]
        predictions = []

        for sample_index, origin in enumerate(split.origins):
            hist_idx = np.arange(origin - dataset.T_in + 1, origin + 1, dtype=np.int64)
            fut_idx = np.arange(origin + 1, origin + dataset.T_out + 1, dtype=np.int64)

            t_hist = _fractional_years(dataset.dates[hist_idx])
            t_future = _fractional_years(dataset.dates[fut_idx])
            design_hist = np.stack([np.ones_like(t_hist), t_hist], axis=1)
            design_future = np.stack([np.ones_like(t_future), t_future], axis=1)

            pixel_series = disp_hist[sample_index].reshape(dataset.T_in, -1)
            coeffs = np.linalg.solve(
                design_hist.T @ design_hist + 1e-6 * np.eye(2, dtype=np.float64),
                design_hist.T @ pixel_series,
            )
            pred = design_future @ coeffs
            predictions.append(pred.reshape(dataset.T_out, 1, *dataset.image_size).astype(np.float32))

        return np.stack(predictions, axis=0)


class SeasonalNaiveBaseline(RuleBasedBaseline):
    name = "Seasonal Naive"

    def predict(self, split: SplitBundle, dataset: CausalDatasetBundle) -> np.ndarray:
        disp_maps_norm = dataset.normalized_disp_maps()
        all_day_of_year = dataset.dates.dayofyear.to_numpy(dtype=np.int64)
        predictions = np.empty_like(split.Y, dtype=np.float32)

        for sample_index, origin in enumerate(split.origins):
            candidate_indices = np.arange(0, origin + 1, dtype=np.int64)
            candidate_doys = all_day_of_year[candidate_indices]

            for horizon, target_index in enumerate(range(origin + 1, origin + dataset.T_out + 1)):
                target_doy = all_day_of_year[target_index]
                day_gap = np.abs(candidate_doys - target_doy)
                circular_gap = np.minimum(day_gap, 366 - day_gap)
                best_history_index = candidate_indices[int(np.argmin(circular_gap))]
                predictions[sample_index, horizon, 0] = disp_maps_norm[best_history_index]

        return predictions


RULE_BASELINE_REGISTRY = {
    "persistence": PersistenceBaseline,
    "linear_extrapolation": LinearExtrapolationBaseline,
    "seasonal_naive": SeasonalNaiveBaseline,
}


def create_rule_baseline(name: str) -> RuleBasedBaseline:
    if name not in RULE_BASELINE_REGISTRY:
        raise KeyError(f"Unknown rule-based baseline: {name}")
    return RULE_BASELINE_REGISTRY[name]()
