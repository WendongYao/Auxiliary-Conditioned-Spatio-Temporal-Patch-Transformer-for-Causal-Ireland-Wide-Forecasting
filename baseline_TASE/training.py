from __future__ import annotations

import csv
from pathlib import Path
import re
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

from .config import DatasetConfig, ExperimentConfig
from .data import CausalDatasetBundle, SplitBundle, load_causal_dataset
from .metrics import compute_forecast_metrics
from .registry import create_deep_model, create_rule_baseline, display_name_for
from .utils import ensure_dir, save_numpy, set_reproducibility, write_csv, write_json


class NumpyForecastDataset(Dataset):
    def __init__(self, X: np.ndarray, Y: np.ndarray, metadata: dict[str, np.ndarray] | None = None):
        self.X = X
        self.Y = Y
        self.metadata = metadata or {}

    def __len__(self) -> int:
        return int(self.X.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        metadata = {
            key: torch.from_numpy(np.asarray(value[index])).float()
            for key, value in self.metadata.items()
        }
        return (
            torch.from_numpy(np.asarray(self.X[index])).float(),
            torch.from_numpy(np.asarray(self.Y[index])).float(),
            metadata,
        )


class NumpyInferenceDataset(Dataset):
    def __init__(self, X: np.ndarray, metadata: dict[str, np.ndarray] | None = None):
        self.X = X
        self.metadata = metadata or {}

    def __len__(self) -> int:
        return int(self.X.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        metadata = {
            key: torch.from_numpy(np.asarray(value[index])).float()
            for key, value in self.metadata.items()
        }
        return torch.from_numpy(np.asarray(self.X[index])).float(), metadata


def _load_dataset_for_model(config: ExperimentConfig) -> CausalDatasetBundle:
    load_raw_disp_maps = config.model_name == "seasonal_naive"
    dataset_config = DatasetConfig(
        root=config.dataset.root,
        variant=config.dataset.variant,
        load_raw_disp_maps=load_raw_disp_maps,
    )
    return load_causal_dataset(
        root=dataset_config.resolved_root(),
        variant=dataset_config.variant,
        load_raw_disp_maps=dataset_config.load_raw_disp_maps,
    )


def _save_common_config(experiment_dir: Path, config: ExperimentConfig) -> None:
    payload = config.to_json_dict()
    payload["display_name"] = display_name_for(config.model_name)
    payload["experiment_dir"] = str(experiment_dir)
    write_json(experiment_dir / "config.json", payload)


def _build_normalized_tile_coord_table(tile_labels: list[str]) -> list[list[float]] | None:
    if not tile_labels:
        return None

    pattern = re.compile(r"E(\d+)N(\d+)")
    coords: list[tuple[float, float]] = []
    for label in tile_labels:
        match = pattern.fullmatch(label)
        if match is None:
            return None
        coords.append((float(match.group(1)), float(match.group(2))))

    xs = [x for x, _ in coords]
    ys = [y for _, y in coords]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)

    normalized: list[list[float]] = []
    for x, y in coords:
        norm_x = 0.0 if x_max == x_min else (x - x_min) / (x_max - x_min)
        norm_y = 0.0 if y_max == y_min else (y - y_min) / (y_max - y_min)
        normalized.append([norm_x, norm_y])
    return normalized


def _resolve_model_kwargs_for_dataset(
    config: ExperimentConfig,
    dataset: CausalDatasetBundle,
) -> dict[str, object]:
    kwargs = dict(config.model_kwargs)
    tile_labels = dataset.tile_labels or []
    if not tile_labels:
        return kwargs

    tile_conditioned_flags = (
        "use_tile_embedding",
        "use_decoder_tile_norm",
        "use_decoder_film",
        "use_decoder_experts",
    )
    if any(bool(kwargs.get(flag, False)) for flag in tile_conditioned_flags) or "num_tiles" in kwargs:
        kwargs["num_tiles"] = len(tile_labels)

    if "tile_coord_table" in kwargs:
        tile_coord_table = _build_normalized_tile_coord_table(tile_labels)
        if tile_coord_table is not None:
            kwargs["tile_coord_table"] = tile_coord_table

    return kwargs


def _build_split_metadata(dataset: CausalDatasetBundle, split: SplitBundle) -> dict[str, np.ndarray]:
    metadata = dataset.build_time_metadata(split.origins)
    if split.sample_metadata:
        metadata.update(split.sample_metadata)
    return metadata


def _metadata_to_device(metadata: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in metadata.items()}


def _unwrap_model_output(
    outputs: torch.Tensor | dict[str, torch.Tensor],
    target: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    if isinstance(outputs, dict):
        full_prediction = outputs["prediction"]
        if "base_prediction" in outputs and "residual_prediction" in outputs:
            base_prediction = outputs["base_prediction"]
            residual_prediction = outputs["residual_prediction"]
            if bool(outputs.get("use_residual_target", False)):
                loss_prediction = residual_prediction
                if target is None:
                    loss_target = residual_prediction
                else:
                    loss_target = target - base_prediction
            else:
                loss_prediction = full_prediction
                loss_target = full_prediction if target is None else target
        else:
            loss_prediction = full_prediction
            loss_target = full_prediction if target is None else target
        return full_prediction, loss_prediction, loss_target, outputs

    return outputs, outputs, target, {}


def _compute_residual_diagnostics(
    dataset: CausalDatasetBundle,
    split: SplitBundle,
    base_prediction: np.ndarray | None,
    final_prediction: np.ndarray,
) -> dict[str, float] | None:
    if base_prediction is None:
        return None

    y_true = dataset.inverse_transform_disp(split.Y)
    y_base = dataset.inverse_transform_disp(base_prediction)
    y_pred = dataset.inverse_transform_disp(final_prediction)
    residual_base = y_true - y_base
    residual_final = y_true - y_pred
    base_variance = float(np.var(residual_base))
    final_variance = float(np.var(residual_final))
    compression = 0.0 if base_variance <= 1e-12 else float((base_variance - final_variance) / base_variance)
    return {
        "residual_variance_base": base_variance,
        "residual_variance_final": final_variance,
        "residual_variance_compression": compression,
    }


def _compute_output_regularization(
    extras: dict[str, torch.Tensor],
    loss_prediction: torch.Tensor,
    loss_target: torch.Tensor,
    criterion: nn.Module,
    full_prediction: torch.Tensor | None = None,
    full_target: torch.Tensor | None = None,
    metadata: dict[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    device = loss_prediction.device
    regularization = torch.zeros((), device=device)

    def _scalar(value: torch.Tensor | float | int, default: float) -> float:
        if value is None:
            return default
        if isinstance(value, torch.Tensor):
            return float(value.detach().item())
        return float(value)

    if "stage1_prediction" in extras:
        stage1_weight = _scalar(extras.get("stage1_loss_weight"), 0.3)
        regularization = regularization + stage1_weight * criterion(extras["stage1_prediction"], loss_target)

    if "tail_loss_weight" in extras:
        tail_weight = _scalar(extras.get("tail_loss_weight"), 0.0)
        tail_start_value = extras.get("tail_start_index")
        tail_start = int(tail_start_value.detach().item()) if isinstance(tail_start_value, torch.Tensor) else int(tail_start_value or (loss_target.shape[1] // 2))
        regularization = regularization + tail_weight * criterion(
            loss_prediction[:, tail_start:],
            loss_target[:, tail_start:],
        )

    if "aux_predictions" in extras:
        aux_predictions = extras["aux_predictions"]
        aux_weights = extras.get("aux_loss_weights")
        if isinstance(aux_weights, torch.Tensor):
            aux_weights = aux_weights.detach().cpu().tolist()
        if aux_weights is None:
            aux_weights = [1.0] * len(aux_predictions)
        for aux_prediction, aux_weight in zip(aux_predictions, aux_weights):
            regularization = regularization + float(aux_weight) * criterion(aux_prediction, loss_target)

    if "differential_loss_weights" in extras:
        diff_weights = extras["differential_loss_weights"]
        if isinstance(diff_weights, torch.Tensor):
            diff_weights = diff_weights.detach().cpu().tolist()
        lambda_d1 = float(diff_weights[0]) if len(diff_weights) > 0 else 0.0
        lambda_d2 = float(diff_weights[1]) if len(diff_weights) > 1 else 0.0
        pred_series = full_prediction if full_prediction is not None else loss_prediction
        target_series = full_target if full_target is not None else loss_target
        if pred_series.shape[1] >= 2 and lambda_d1 > 0.0:
            d1_pred = pred_series[:, 1:] - pred_series[:, :-1]
            d1_target = target_series[:, 1:] - target_series[:, :-1]
            regularization = regularization + lambda_d1 * criterion(d1_pred, d1_target)
        if pred_series.shape[1] >= 3 and lambda_d2 > 0.0:
            d1_pred = pred_series[:, 1:] - pred_series[:, :-1]
            d1_target = target_series[:, 1:] - target_series[:, :-1]
            d2_pred = d1_pred[:, 1:] - d1_pred[:, :-1]
            d2_target = d1_target[:, 1:] - d1_target[:, :-1]
            regularization = regularization + lambda_d2 * criterion(d2_pred, d2_target)

    if "aux_prediction" in extras and metadata is not None and "aux_target" in metadata:
        aux_weight = _scalar(extras.get("aux_loss_weight"), 1.0)
        regularization = regularization + aux_weight * criterion(extras["aux_prediction"], metadata["aux_target"])

    if "expert_weights" in extras:
        expert_weights = extras["expert_weights"]
        balance_weight = _scalar(extras.get("expert_balance_weight"), 0.0)
        entropy_weight = _scalar(extras.get("expert_entropy_weight"), 0.0)
        if expert_weights.ndim >= 2:
            num_experts = expert_weights.shape[-1]
            mean_usage = expert_weights.mean(dim=0)
            target_usage = torch.full_like(mean_usage, 1.0 / max(num_experts, 1))
            balance_loss = torch.mean((mean_usage - target_usage) ** 2)
            entropy = -(expert_weights.clamp_min(1e-8) * torch.log(expert_weights.clamp_min(1e-8))).sum(dim=-1).mean()
            regularization = regularization + balance_weight * balance_loss - entropy_weight * entropy

    return regularization


def _build_scheduler(
    optimizer: optim.Optimizer,
    config: ExperimentConfig,
) -> optim.lr_scheduler.LRScheduler | optim.lr_scheduler.ReduceLROnPlateau:
    scheduler_name = config.training.scheduler_name
    if scheduler_name == "plateau":
        return optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            patience=config.training.scheduler_patience,
            factor=config.training.scheduler_factor,
        )

    if scheduler_name == "warmup_cosine":
        warmup_epochs = max(int(config.training.warmup_epochs), 0)
        max_epochs = max(int(config.training.max_epochs), 1)
        min_lr = float(config.training.scheduler_min_lr)

        if warmup_epochs <= 0:
            return optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=max_epochs,
                eta_min=min_lr,
            )

        warmup = optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=0.1,
            end_factor=1.0,
            total_iters=warmup_epochs,
        )
        cosine_epochs = max(max_epochs - warmup_epochs, 1)
        cosine = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=cosine_epochs,
            eta_min=min_lr,
        )
        return optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup, cosine],
            milestones=[warmup_epochs],
        )

    raise ValueError(f"Unsupported scheduler_name: {scheduler_name}")


def _inflate_patch_input_parameter(
    source: torch.Tensor,
    target_shape: torch.Size,
    patch_area: int,
) -> torch.Tensor | None:
    if source.ndim == 1 and len(target_shape) == 1:
        old_dim = int(source.shape[0])
        new_dim = int(target_shape[0])
        if new_dim <= old_dim or old_dim % patch_area != 0 or new_dim % patch_area != 0:
            return None
        result = torch.zeros(new_dim, dtype=source.dtype)
        result[:old_dim] = source
        template = source[:patch_area]
        for start in range(old_dim, new_dim, patch_area):
            result[start : start + patch_area] = template
        return result

    if source.ndim == 2 and len(target_shape) == 2:
        out_dim, old_dim = int(source.shape[0]), int(source.shape[1])
        target_out, new_dim = int(target_shape[0]), int(target_shape[1])
        if out_dim == target_out and new_dim > old_dim and old_dim % patch_area == 0 and new_dim % patch_area == 0:
            result = torch.zeros(target_out, new_dim, dtype=source.dtype)
            result[:, :old_dim] = source
            template = source[:, :patch_area]
            for start in range(old_dim, new_dim, patch_area):
                result[:, start : start + patch_area] = template
            return result
        if old_dim == new_dim and target_out > out_dim and out_dim % patch_area == 0 and target_out % patch_area == 0:
            result = torch.zeros(target_out, new_dim, dtype=source.dtype)
            result[:out_dim] = source
            template = source[:patch_area]
            for start in range(out_dim, target_out, patch_area):
                result[start : start + patch_area] = template
            return result
        return None

    if source.ndim == 4 and len(target_shape) == 4:
        out_dim, old_in, k_h, k_w = [int(v) for v in source.shape]
        target_out, new_in, target_k_h, target_k_w = [int(v) for v in target_shape]
        if out_dim != target_out or k_h != target_k_h or k_w != target_k_w or new_in <= old_in:
            return None
        result = torch.zeros(target_out, new_in, k_h, k_w, dtype=source.dtype)
        result[:, :old_in] = source
        template = source[:, :1]
        for channel in range(old_in, new_in):
            result[:, channel : channel + 1] = template
        return result

    return None


def _channel_semantics_for_model(model_name: str, input_channels: int) -> list[str] | None:
    if input_channels == 6:
        return ["disp", "velocity", "acceleration", "day_sin", "day_cos", "time_mask"]
    if model_name == "apt_multiscale_decoder_p4_ireland_u_5ch_notimemask" and input_channels == 5:
        return ["disp", "velocity", "acceleration", "day_sin", "day_cos"]
    if model_name in {"apt_multiscale_decoder_p4_ireland_ue7_u", "apt_multiscale_decoder_p4_ireland_ue7_multitask"} and input_channels == 7:
        return ["disp_u", "velocity_u", "acceleration_u", "disp_e", "day_sin", "day_cos", "time_mask"]
    if model_name in {"apt_multiscale_decoder_p4_ireland_ue9_u", "apt_multiscale_decoder_p4_ireland_ue9_multitask"} and input_channels == 9:
        return [
            "disp_u",
            "velocity_u",
            "acceleration_u",
            "disp_e",
            "velocity_e",
            "acceleration_e",
            "day_sin",
            "day_cos",
            "time_mask",
        ]
    return None


def _source_semantic_name(name: str) -> str:
    if name.endswith("_u") or name.endswith("_e"):
        return name.rsplit("_", maxsplit=1)[0]
    return name


def _remap_parameter_channels(
    source: torch.Tensor,
    target_shape: torch.Size,
    source_channels: list[str],
    target_channels: list[str],
    patch_area: int,
) -> torch.Tensor | None:
    source_index = {_source_semantic_name(name): idx for idx, name in enumerate(source_channels)}
    target_index = [_source_semantic_name(name) for name in target_channels]

    if source.ndim == 1 and len(target_shape) == 1:
        if source.shape[0] != len(source_channels) * patch_area or target_shape[0] != len(target_channels) * patch_area:
            return None
        reshaped = source.reshape(len(source_channels), patch_area)
        remapped = torch.stack([reshaped[source_index[name]] for name in target_index], dim=0)
        return remapped.reshape(target_shape)

    if source.ndim == 2 and len(target_shape) == 2:
        source_out, source_in = source.shape
        target_out, target_in = int(target_shape[0]), int(target_shape[1])
        if source_in == len(source_channels) * patch_area and target_in == len(target_channels) * patch_area and source_out == target_out:
            reshaped = source.reshape(source_out, len(source_channels), patch_area)
            remapped = torch.stack([reshaped[:, source_index[name], :] for name in target_index], dim=1)
            return remapped.reshape(target_shape)
        if source_out == len(source_channels) * patch_area and target_out == len(target_channels) * patch_area and source_in == target_in:
            reshaped = source.reshape(len(source_channels), patch_area, source_in)
            remapped = torch.stack([reshaped[source_index[name], :, :] for name in target_index], dim=0)
            return remapped.reshape(target_shape)
        return None

    if source.ndim == 4 and len(target_shape) == 4:
        source_out, source_in, kernel_h, kernel_w = source.shape
        target_out, target_in, target_kernel_h, target_kernel_w = [int(v) for v in target_shape]
        if source_in != len(source_channels) or target_in != len(target_channels):
            return None
        if source_out != target_out or kernel_h != target_kernel_h or kernel_w != target_kernel_w:
            return None
        return torch.stack([source[:, source_index[name], :, :] for name in target_index], dim=1)

    return None


def _maybe_inflate_input_projection_state(
    model: nn.Module,
    checkpoint_state: dict[str, torch.Tensor],
    config: ExperimentConfig,
    source_input_channels: int | None = None,
) -> list[str]:
    adapted_keys: list[str] = []
    patch_size = None
    backbone = getattr(model, "backbone", None)
    if backbone is not None and hasattr(backbone, "patch_size"):
        patch_size = int(backbone.patch_size)
    elif hasattr(model, "patch_size"):
        patch_size = int(model.patch_size)
    if patch_size is None:
        return adapted_keys

    patch_area = patch_size * patch_size
    model_state = model.state_dict()
    target_input_channels = getattr(backbone, "input_channels", getattr(model, "input_channels", None))
    if target_input_channels is None:
        patch_norm_key = "backbone.patch_norm.weight" if "backbone.patch_norm.weight" in model_state else "patch_norm.weight"
        if patch_norm_key in model_state:
            patch_norm_shape = model_state[patch_norm_key].shape
            if len(patch_norm_shape) == 1 and int(patch_norm_shape[0]) % patch_area == 0:
                target_input_channels = int(patch_norm_shape[0]) // patch_area
    target_channels = _channel_semantics_for_model(config.model_name, int(target_input_channels)) if target_input_channels is not None else None
    source_channels = None
    if source_input_channels is not None and target_channels is not None:
        source_channels = _channel_semantics_for_model("apt_multiscale_decoder_p4_ireland_u_6ch", source_input_channels)
    for key in (
        "backbone.patch_norm.weight",
        "backbone.patch_norm.bias",
        "backbone.patch_proj.weight",
        "backbone.decoder.1.weight",
        "backbone.decoder.1.bias",
        "backbone.final_conv.weight",
        "backbone.low_skip_extractor.0.weight",
        "patch_norm.weight",
        "patch_norm.bias",
        "patch_proj.weight",
        "decoder.1.weight",
        "decoder.1.bias",
        "final_conv.weight",
        "low_skip_extractor.0.weight",
    ):
        if key not in checkpoint_state or key not in model_state:
            continue
        source = checkpoint_state[key]
        target = model_state[key]
        if tuple(source.shape) == tuple(target.shape):
            continue
        if source_channels is not None and target_channels is not None:
            remapped = _remap_parameter_channels(source, target.shape, source_channels, target_channels, patch_area)
            if remapped is not None:
                checkpoint_state[key] = remapped
                adapted_keys.append(key)
                continue
        inflated = _inflate_patch_input_parameter(source, target.shape, patch_area)
        if inflated is not None:
            checkpoint_state[key] = inflated
            adapted_keys.append(key)
    return adapted_keys


def _maybe_expand_tile_embedding_state(
    model: nn.Module,
    checkpoint_state: dict[str, torch.Tensor],
) -> list[str]:
    adapted_keys: list[str] = []
    model_state = model.state_dict()
    for key in (
        "backbone.tile_embedding.weight",
        "tile_embedding.weight",
    ):
        if key not in checkpoint_state or key not in model_state:
            continue
        source = checkpoint_state[key]
        target = model_state[key]
        if tuple(source.shape) == tuple(target.shape):
            continue
        if source.ndim != 2 or target.ndim != 2:
            continue
        source_rows, source_dim = int(source.shape[0]), int(source.shape[1])
        target_rows, target_dim = int(target.shape[0]), int(target.shape[1])
        if source_dim != target_dim or target_rows <= source_rows:
            continue
        expanded = torch.zeros(target_rows, target_dim, dtype=source.dtype)
        expanded[:source_rows] = source
        source_mean = source.mean(dim=0, keepdim=True)
        for row in range(source_rows, target_rows):
            expanded[row] = source_mean
        checkpoint_state[key] = expanded
        adapted_keys.append(key)
    return adapted_keys


def _maybe_initialize_from_checkpoint(model: nn.Module, config: ExperimentConfig) -> None:
    checkpoint_path = config.training.init_checkpoint_path
    if checkpoint_path is None:
        return

    checkpoint = torch.load(Path(checkpoint_path).resolve(), map_location="cpu")
    checkpoint_state = dict(checkpoint["state_dict"])
    adapted_keys = _maybe_inflate_input_projection_state(
        model,
        checkpoint_state,
        config,
        source_input_channels=int(checkpoint.get("input_channels", 0)) or None,
    )
    adapted_keys.extend(_maybe_expand_tile_embedding_state(model, checkpoint_state))
    if adapted_keys:
        print(f"Inflated checkpoint input parameters: {adapted_keys}", flush=True)
    load_result = model.load_state_dict(
        checkpoint_state,
        strict=config.training.init_strict,
    )
    if not config.training.init_strict:
        missing_keys = list(getattr(load_result, "missing_keys", []))
        unexpected_keys = list(getattr(load_result, "unexpected_keys", []))
        if missing_keys:
            print(f"Checkpoint init missing keys ({len(missing_keys)}): {missing_keys}", flush=True)
        if unexpected_keys:
            print(f"Checkpoint init unexpected keys ({len(unexpected_keys)}): {unexpected_keys}", flush=True)


def _read_existing_log_rows(path: Path) -> list[dict[str, float | int]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows: list[dict[str, float | int]] = []
        for row in reader:
            parsed: dict[str, float | int] = {}
            for key, value in row.items():
                if value is None:
                    continue
                if key == "epoch" or key == "grad_accum_steps":
                    parsed[key] = int(float(value))
                else:
                    parsed[key] = float(value)
            rows.append(parsed)
    return rows


def _build_training_checkpoint(
    *,
    model: nn.Module,
    optimizer: optim.Optimizer,
    scheduler: optim.lr_scheduler.LRScheduler | optim.lr_scheduler.ReduceLROnPlateau,
    config: ExperimentConfig,
    epoch: int,
    best_val_loss: float,
    epochs_without_improvement: int,
    image_size: tuple[int, int],
    input_shape: np.ndarray,
    target_shape: np.ndarray,
) -> dict[str, object]:
    return {
        "state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "epoch": epoch,
        "best_val_loss": best_val_loss,
        "epochs_without_improvement": epochs_without_improvement,
        "model_name": config.model_name,
        "model_kwargs": config.model_kwargs,
        "input_channels": int(input_shape.shape[2]),
        "input_len": int(input_shape.shape[1]),
        "output_len": int(target_shape.shape[1]),
        "image_size": image_size,
    }


def _configure_trainable_parameters(model: nn.Module, config: ExperimentConfig) -> tuple[int, int]:
    keywords = [keyword for keyword in config.training.trainable_parameter_keywords if keyword]
    if not keywords:
        total_parameters = sum(parameter.numel() for parameter in model.parameters())
        return total_parameters, total_parameters

    total_parameters = 0
    trainable_parameters = 0
    for name, parameter in model.named_parameters():
        total_parameters += parameter.numel()
        parameter.requires_grad = any(keyword in name for keyword in keywords)
        if parameter.requires_grad:
            trainable_parameters += parameter.numel()
    return trainable_parameters, total_parameters


def run_rule_based_experiment(config: ExperimentConfig) -> dict[str, object]:
    dataset = _load_dataset_for_model(config)
    experiment_dir = ensure_dir(config.experiment_dir)
    _save_common_config(experiment_dir, config)

    baseline = create_rule_baseline(config.model_name)
    y_val_pred = baseline.predict(dataset.val, dataset)
    y_test_pred = baseline.predict(dataset.test, dataset)

    metrics_val = compute_forecast_metrics(dataset.val.Y, y_val_pred, inverse_transform=dataset.inverse_transform_disp)
    metrics_test = compute_forecast_metrics(dataset.test.Y, y_test_pred, inverse_transform=dataset.inverse_transform_disp)

    write_json(experiment_dir / "metrics_val.json", metrics_val)
    write_json(experiment_dir / "metrics_test.json", metrics_test)
    if config.save_predictions:
        save_numpy(experiment_dir / "pred_test.npy", y_test_pred.astype(np.float32))

    return {
        "experiment_dir": experiment_dir,
        "metrics_val": metrics_val,
        "metrics_test": metrics_test,
    }


def fit_deep_model(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    config: ExperimentConfig,
    train_metadata: dict[str, np.ndarray] | None = None,
    val_metadata: dict[str, np.ndarray] | None = None,
) -> Path:
    set_reproducibility(config.training.seed, deterministic=config.training.deterministic)
    experiment_dir = ensure_dir(config.experiment_dir)
    _save_common_config(experiment_dir, config)
    progress_log_path = experiment_dir / "progress.log"
    train_log_path = experiment_dir / "train_log.csv"
    resume_checkpoint_path = config.training.resume_checkpoint_path
    if resume_checkpoint_path is None:
        progress_log_path.write_text("", encoding="utf-8")

    image_size = (int(X_train.shape[-2]), int(X_train.shape[-1]))
    model = create_deep_model(
        config.model_name,
        input_channels=int(X_train.shape[2]),
        image_size=image_size,
        input_len=int(X_train.shape[1]),
        output_len=int(Y_train.shape[1]),
        model_kwargs=config.model_kwargs,
    )
    resume_checkpoint = None
    if resume_checkpoint_path is not None:
        resume_checkpoint = torch.load(Path(resume_checkpoint_path).resolve(), map_location="cpu")
        model.load_state_dict(resume_checkpoint["state_dict"])
    else:
        _maybe_initialize_from_checkpoint(model, config)
    trainable_parameter_count, total_parameter_count = _configure_trainable_parameters(model, config)
    if trainable_parameter_count <= 0:
        raise ValueError("No trainable parameters remain after applying trainable_parameter_keywords.")
    device = torch.device(config.training.device)
    model = model.to(device)

    train_loader = DataLoader(
        NumpyForecastDataset(X_train, Y_train, metadata=train_metadata),
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=config.training.num_workers,
    )
    val_loader = DataLoader(
        NumpyForecastDataset(X_val, Y_val, metadata=val_metadata),
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=config.training.num_workers,
    )

    criterion = nn.SmoothL1Loss()
    optimizer = optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )
    scheduler = _build_scheduler(optimizer, config)

    best_checkpoint_path = experiment_dir / "best_model.pth"
    latest_checkpoint_path = experiment_dir / "last_checkpoint.pth"
    log_rows: list[dict[str, float | int]] = _read_existing_log_rows(train_log_path) if resume_checkpoint_path is not None else []
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    start_epoch = 1
    grad_accum_steps = max(int(config.training.grad_accum_steps), 1)
    training_start = time.perf_counter()
    elapsed_seconds_before_resume = 0.0
    if resume_checkpoint is not None:
        optimizer.load_state_dict(resume_checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(resume_checkpoint["scheduler_state_dict"])
        best_val_loss = float(resume_checkpoint.get("best_val_loss", float("inf")))
        epochs_without_improvement = int(resume_checkpoint.get("epochs_without_improvement", 0))
        start_epoch = int(resume_checkpoint["epoch"]) + 1
        if log_rows:
            elapsed_seconds_before_resume = float(log_rows[-1].get("elapsed_seconds", 0.0))
    print(
        (
            f"Trainable parameters: {trainable_parameter_count:,} / "
            f"{total_parameter_count:,} ({100.0 * trainable_parameter_count / max(total_parameter_count, 1):.2f}%)"
        ),
        flush=True,
    )
    with progress_log_path.open("a", encoding="utf-8") as handle:
        handle.write(
            (
                f"Trainable parameters: {trainable_parameter_count:,} / "
                f"{total_parameter_count:,} ({100.0 * trainable_parameter_count / max(total_parameter_count, 1):.2f}%)\n"
            )
        )
    if resume_checkpoint_path is not None:
        with progress_log_path.open("a", encoding="utf-8") as handle:
            handle.write(
                (
                    f"Resumed from {Path(resume_checkpoint_path).resolve()} at epoch {start_epoch - 1} "
                    f"with best_val_loss={best_val_loss:.6f} and epochs_without_improvement={epochs_without_improvement}.\n"
                )
            )

    for epoch in range(start_epoch, config.training.max_epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        train_loss_total = 0.0
        optimizer.zero_grad(set_to_none=True)
        for batch_index, (batch_x, batch_y, batch_metadata) in enumerate(train_loader, start=1):
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            batch_metadata = _metadata_to_device(batch_metadata, device)
            outputs = model(batch_x, batch_metadata)
            full_prediction, loss_prediction, loss_target, extras = _unwrap_model_output(outputs, batch_y)
            loss = criterion(loss_prediction, loss_target)
            loss = loss + _compute_output_regularization(
                extras,
                loss_prediction,
                loss_target,
                criterion,
                full_prediction=full_prediction,
                full_target=batch_y,
                metadata=batch_metadata,
            )
            (loss / grad_accum_steps).backward()
            if batch_index % grad_accum_steps == 0 or batch_index == len(train_loader):
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            train_loss_total += float(loss.item())

        avg_train_loss = train_loss_total / max(len(train_loader), 1)

        model.eval()
        val_loss_total = 0.0
        with torch.no_grad():
            for batch_x, batch_y, batch_metadata in val_loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                batch_metadata = _metadata_to_device(batch_metadata, device)
                outputs = model(batch_x, batch_metadata)
                full_prediction, loss_prediction, loss_target, extras = _unwrap_model_output(outputs, batch_y)
                loss = criterion(loss_prediction, loss_target)
                loss = loss + _compute_output_regularization(
                    extras,
                    loss_prediction,
                    loss_target,
                    criterion,
                    full_prediction=full_prediction,
                    full_target=batch_y,
                    metadata=batch_metadata,
                )
                val_loss_total += float(loss.item())
        avg_val_loss = val_loss_total / max(len(val_loader), 1)
        epoch_duration = time.perf_counter() - epoch_start
        elapsed = elapsed_seconds_before_resume + (time.perf_counter() - training_start)
        avg_epoch_time = elapsed / epoch
        remaining_epochs = max(config.training.max_epochs - epoch, 0)
        eta_seconds = avg_epoch_time * remaining_epochs

        if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(avg_val_loss)
        else:
            scheduler.step()
        log_rows.append(
            {
                "epoch": epoch,
                "train_loss": avg_train_loss,
                "val_loss": avg_val_loss,
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                "grad_accum_steps": grad_accum_steps,
                "epoch_seconds": epoch_duration,
                "elapsed_seconds": elapsed,
                "eta_seconds": eta_seconds,
            }
        )
        print(
            (
                f"[Epoch {epoch}/{config.training.max_epochs}] "
                f"train={avg_train_loss:.6f} "
                f"val={avg_val_loss:.6f} "
                f"lr={float(optimizer.param_groups[0]['lr']):.6e} "
                f"epoch_time={epoch_duration:.1f}s "
                f"elapsed={elapsed/60.0:.1f}m "
                f"eta={eta_seconds/60.0:.1f}m"
            ),
            flush=True,
        )
        with progress_log_path.open("a", encoding="utf-8") as handle:
            handle.write(
                (
                    f"[Epoch {epoch}/{config.training.max_epochs}] "
                    f"train={avg_train_loss:.6f} "
                    f"val={avg_val_loss:.6f} "
                    f"lr={float(optimizer.param_groups[0]['lr']):.6e} "
                    f"epoch_time={epoch_duration:.1f}s "
                    f"elapsed={elapsed/60.0:.1f}m "
                    f"eta={eta_seconds/60.0:.1f}m\n"
                )
            )
        write_csv(train_log_path, log_rows)

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            epochs_without_improvement = 0
            checkpoint_payload = _build_training_checkpoint(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                config=config,
                epoch=epoch,
                best_val_loss=best_val_loss,
                epochs_without_improvement=epochs_without_improvement,
                image_size=image_size,
                input_shape=X_train,
                target_shape=Y_train,
            )
            checkpoint_payload["best_val_loss"] = best_val_loss
            checkpoint_payload["epochs_without_improvement"] = epochs_without_improvement
            torch.save(checkpoint_payload, best_checkpoint_path)
        else:
            epochs_without_improvement += 1
            checkpoint_payload = _build_training_checkpoint(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                config=config,
                epoch=epoch,
                best_val_loss=best_val_loss,
                epochs_without_improvement=epochs_without_improvement,
                image_size=image_size,
                input_shape=X_train,
                target_shape=Y_train,
            )

        if config.training.save_latest_checkpoint:
            torch.save(checkpoint_payload, latest_checkpoint_path)

        if epochs_without_improvement >= config.training.patience:
            print(
                f"Early stopping triggered at epoch {epoch} after {epochs_without_improvement} epochs without improvement.",
                flush=True,
            )
            with progress_log_path.open("a", encoding="utf-8") as handle:
                handle.write(
                    f"Early stopping triggered at epoch {epoch} after {epochs_without_improvement} epochs without improvement.\n"
                )
            break

    if epochs_without_improvement < config.training.patience:
        print(f"Training finished at epoch {len(log_rows)} without early stopping.", flush=True)
        with progress_log_path.open("a", encoding="utf-8") as handle:
            handle.write(f"Training finished at epoch {len(log_rows)} without early stopping.\n")
    write_csv(train_log_path, log_rows)
    return best_checkpoint_path


def predict_deep_model(
    X: np.ndarray,
    checkpoint_path: Path,
    config: ExperimentConfig,
    metadata: dict[str, np.ndarray] | None = None,
    return_aux: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, np.ndarray]]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model = create_deep_model(
        checkpoint["model_name"],
        input_channels=int(checkpoint["input_channels"]),
        image_size=tuple(checkpoint["image_size"]),
        input_len=int(checkpoint["input_len"]),
        output_len=int(checkpoint["output_len"]),
        model_kwargs=checkpoint.get("model_kwargs", config.model_kwargs),
    )
    model.load_state_dict(checkpoint["state_dict"])
    device = torch.device(config.training.device)
    model = model.to(device)
    model.eval()

    loader = DataLoader(
        NumpyInferenceDataset(X, metadata=metadata),
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=config.training.num_workers,
    )

    predictions = []
    aux_predictions: dict[str, list[np.ndarray]] = {}
    with torch.no_grad():
        for batch_x, batch_metadata in loader:
            batch_x = batch_x.to(device)
            batch_metadata = _metadata_to_device(batch_metadata, device)
            outputs = model(batch_x, batch_metadata)
            full_prediction, _, _, extras = _unwrap_model_output(outputs, None)
            predictions.append(full_prediction.cpu().numpy().astype(np.float32))
            if return_aux and extras:
                for key in ("base_prediction", "residual_prediction"):
                    if key in extras:
                        aux_predictions.setdefault(key, []).append(extras[key].cpu().numpy().astype(np.float32))

    full_predictions = np.concatenate(predictions, axis=0)
    if not return_aux:
        return full_predictions

    concatenated_aux = {
        key: np.concatenate(value, axis=0)
        for key, value in aux_predictions.items()
    }
    return full_predictions, concatenated_aux


def run_deep_experiment(config: ExperimentConfig) -> dict[str, object]:
    dataset = _load_dataset_for_model(config)
    config.model_kwargs = _resolve_model_kwargs_for_dataset(config, dataset)
    experiment_dir = ensure_dir(config.experiment_dir)
    last_checkpoint_path = experiment_dir / "last_checkpoint.pth"
    train_metadata = _build_split_metadata(dataset, dataset.train)
    val_metadata = _build_split_metadata(dataset, dataset.val)
    test_metadata = _build_split_metadata(dataset, dataset.test)

    best_checkpoint_path = fit_deep_model(
        X_train=dataset.train.X,
        Y_train=dataset.train.Y,
        X_val=dataset.val.X,
        Y_val=dataset.val.Y,
        config=config,
        train_metadata=train_metadata,
        val_metadata=val_metadata,
    )

    val_predictions = predict_deep_model(dataset.val.X, best_checkpoint_path, config, metadata=val_metadata, return_aux=True)
    test_predictions = predict_deep_model(dataset.test.X, best_checkpoint_path, config, metadata=test_metadata, return_aux=True)
    if isinstance(val_predictions, tuple):
        y_val_pred, val_aux = val_predictions
    else:
        y_val_pred, val_aux = val_predictions, {}
    if isinstance(test_predictions, tuple):
        y_test_pred, test_aux = test_predictions
    else:
        y_test_pred, test_aux = test_predictions, {}

    metrics_val = compute_forecast_metrics(dataset.val.Y, y_val_pred, inverse_transform=dataset.inverse_transform_disp)
    metrics_test = compute_forecast_metrics(dataset.test.Y, y_test_pred, inverse_transform=dataset.inverse_transform_disp)
    residual_val = _compute_residual_diagnostics(dataset, dataset.val, val_aux.get("base_prediction"), y_val_pred)
    residual_test = _compute_residual_diagnostics(dataset, dataset.test, test_aux.get("base_prediction"), y_test_pred)
    if residual_val is not None:
        metrics_val.update(residual_val)
    if residual_test is not None:
        metrics_test.update(residual_test)

    write_json(experiment_dir / "metrics_val.json", metrics_val)
    write_json(experiment_dir / "metrics_test.json", metrics_test)
    if config.save_predictions:
        save_numpy(experiment_dir / "pred_test.npy", y_test_pred.astype(np.float32))
        if "base_prediction" in test_aux:
            save_numpy(experiment_dir / "pred_test_base.npy", test_aux["base_prediction"].astype(np.float32))
        if "residual_prediction" in test_aux:
            save_numpy(experiment_dir / "pred_test_residual.npy", test_aux["residual_prediction"].astype(np.float32))

    return {
        "experiment_dir": experiment_dir,
        "best_checkpoint_path": best_checkpoint_path,
        "last_checkpoint_path": last_checkpoint_path,
        "metrics_val": metrics_val,
        "metrics_test": metrics_test,
    }
