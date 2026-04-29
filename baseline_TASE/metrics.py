from __future__ import annotations

from typing import Callable

import numpy as np


def _safe_r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = y_true.astype(np.float64)
    y_pred = y_pred.astype(np.float64)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    if ss_tot <= 1e-12:
        return 0.0
    return float(1.0 - (ss_res / ss_tot))


def compute_forecast_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    inverse_transform: Callable[[np.ndarray], np.ndarray] | None = None,
) -> dict[str, float | list[float]]:
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Mismatched shapes: {y_true.shape} vs {y_pred.shape}")

    if inverse_transform is not None:
        y_true = inverse_transform(y_true)
        y_pred = inverse_transform(y_pred)

    errors = y_pred - y_true
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    mae = float(np.mean(np.abs(errors)))
    r2 = _safe_r2_score(y_true.reshape(-1), y_pred.reshape(-1))

    rmse_by_horizon = []
    mae_by_horizon = []
    r2_by_horizon = []

    for horizon in range(y_true.shape[1]):
        y_true_h = y_true[:, horizon].reshape(-1)
        y_pred_h = y_pred[:, horizon].reshape(-1)
        horizon_error = y_pred_h - y_true_h
        rmse_by_horizon.append(float(np.sqrt(np.mean(horizon_error ** 2))))
        mae_by_horizon.append(float(np.mean(np.abs(horizon_error))))
        r2_by_horizon.append(_safe_r2_score(y_true_h, y_pred_h))

    metrics = {
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "rmse_by_horizon": rmse_by_horizon,
        "mae_by_horizon": mae_by_horizon,
        "r2_by_horizon": r2_by_horizon,
        "rmse_t+1": rmse_by_horizon[0],
        "rmse_t+10": rmse_by_horizon[-1],
    }
    return metrics
