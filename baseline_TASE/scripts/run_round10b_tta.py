from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from baseline_TASE.constants import PROJECT_ROOT
from baseline_TASE.data import load_causal_dataset
from baseline_TASE.metrics import compute_forecast_metrics
from baseline_TASE.registry import build_default_experiment_config, create_deep_model
from baseline_TASE.training import NumpyForecastDataset, _build_split_metadata, _metadata_to_device
from baseline_TASE.utils import ensure_dir, save_numpy, set_reproducibility, write_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Round 10-B: lightweight test-time adaptation for nationwide APT.")
    parser.add_argument("--model", type=str, default="apt_multiscale_adapter_p4_ireland_u_6ch")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "experiments_multitile_round8" / "apt_multiscale_adapter_p4_ireland_u_6ch" / "best_model.pth",
    )
    parser.add_argument(
        "--anchor-metrics",
        type=Path,
        default=PROJECT_ROOT / "experiments_multitile_joint" / "apt_multiscale_decoder_p4_ireland_u_6ch" / "metrics_test.json",
    )
    parser.add_argument(
        "--adapter-metrics",
        type=Path,
        default=PROJECT_ROOT / "experiments_multitile_round8" / "apt_multiscale_adapter_p4_ireland_u_6ch" / "metrics_test.json",
    )
    parser.add_argument("--dataset-root", type=Path, default=PROJECT_ROOT / "data" / "processed" / "ireland_multitile_u_joint_e32n34")
    parser.add_argument("--dataset-variant", type=str, default="target_6ch_time_mask")
    parser.add_argument("--experiments-root", type=Path, default=PROJECT_ROOT / "experiments_multitile_round10b")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--tta-lr", type=float, default=1e-4)
    parser.add_argument("--tta-weight-decay", type=float, default=1e-5)
    parser.add_argument("--steps-list", type=str, default="1,3")
    parser.add_argument("--mask-ratios", type=str, default="0.15,0.25")
    parser.add_argument("--seed", type=int, default=20260407)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


def parse_float_list(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def parse_int_list(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def build_pixel_mask(
    x_hist: torch.Tensor,
    patch_size: int,
    mask_ratio: float,
    seed: int,
) -> torch.Tensor:
    batch_size, steps, _, height, width = x_hist.shape
    patch_rows = height // patch_size
    patch_cols = width // patch_size
    num_tokens = steps * patch_rows * patch_cols
    num_keep = max(int(num_tokens * (1.0 - mask_ratio)), 1)

    generator = torch.Generator(device=x_hist.device)
    generator.manual_seed(seed)
    noise = torch.rand((batch_size, num_tokens), device=x_hist.device, generator=generator)
    ids_shuffle = torch.argsort(noise, dim=1)
    ids_keep = ids_shuffle[:, :num_keep]

    mask = torch.ones((batch_size, num_tokens), device=x_hist.device)
    mask.scatter_(1, ids_keep, 0.0)
    mask = mask.view(batch_size, steps, patch_rows, patch_cols, 1, 1)
    mask = mask.expand(-1, -1, -1, -1, patch_size, patch_size)
    mask = mask.reshape(batch_size, steps, height, width).unsqueeze(2)
    return mask


def apply_history_mask(x_hist: torch.Tensor, pixel_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    original_valid = (x_hist[:, :, 5:6] > 0.5).float()
    effective_mask = pixel_mask * original_valid
    keep = 1.0 - effective_mask

    x_masked = x_hist.clone()
    x_masked[:, :, 0:3] = x_masked[:, :, 0:3] * keep
    x_masked[:, :, 5:6] = x_masked[:, :, 5:6] * keep
    return x_masked, effective_mask


def masked_history_recon_loss(
    recon: torch.Tensor,
    target_disp: torch.Tensor,
    pixel_mask: torch.Tensor,
) -> torch.Tensor:
    loss = F.smooth_l1_loss(recon, target_disp, reduction="none")
    denom = pixel_mask.sum().clamp_min(1.0)
    return (loss * pixel_mask).sum() / denom


def load_model_from_checkpoint(
    model_name: str,
    checkpoint_path: Path,
    input_channels: int,
    image_size: tuple[int, int],
    input_len: int,
    output_len: int,
    model_kwargs: dict[str, object],
    device: torch.device,
) -> torch.nn.Module:
    model = create_deep_model(
        model_name,
        input_channels=input_channels,
        image_size=image_size,
        input_len=input_len,
        output_len=output_len,
        model_kwargs=model_kwargs,
    )
    checkpoint = torch.load(checkpoint_path.resolve(), map_location="cpu")
    model.load_state_dict(checkpoint["state_dict"], strict=False)
    model.to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    trainable = 0
    total = 0
    for name, parameter in model.named_parameters():
        total += parameter.numel()
        if "decoder_adapter" in name:
            parameter.requires_grad = True
            trainable += parameter.numel()
    if trainable <= 0:
        raise ValueError("No decoder_adapter parameters were found for test-time adaptation.")
    print(f"TTA trainable parameters: {trainable:,} / {total:,} ({100.0 * trainable / max(total, 1):.2f}%)", flush=True)
    return model


def evaluate_model(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> np.ndarray:
    predictions = []
    model.eval()
    with torch.no_grad():
        for batch_x, _, batch_metadata in loader:
            batch_x = batch_x.to(device)
            batch_metadata = _metadata_to_device(batch_metadata, device)
            outputs = model(batch_x, batch_metadata)
            predictions.append(outputs["prediction"].detach().cpu().numpy())
    return np.concatenate(predictions, axis=0)


def run_tta_for_loader(
    model_name: str,
    checkpoint_path: Path,
    dataset_root: Path,
    dataset_variant: str,
    batch_size: int,
    steps: int,
    mask_ratio: float,
    tta_lr: float,
    tta_weight_decay: float,
    seed: int,
    device: torch.device,
    run_dir: Path,
) -> dict[str, object]:
    config = build_default_experiment_config(model_name)
    config.dataset.root = dataset_root
    config.dataset.variant = dataset_variant
    dataset = load_causal_dataset(root=dataset_root, variant=dataset_variant, load_raw_disp_maps=False)
    split = dataset.test
    metadata = _build_split_metadata(dataset, split)
    loader = DataLoader(
        NumpyForecastDataset(split.X, split.Y, metadata=metadata),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = load_model_from_checkpoint(
        model_name=model_name,
        checkpoint_path=checkpoint_path,
        input_channels=int(split.X.shape[2]),
        image_size=(int(split.X.shape[-2]), int(split.X.shape[-1])),
        input_len=int(split.X.shape[1]),
        output_len=int(split.Y.shape[1]),
        model_kwargs=config.model_kwargs,
        device=device,
    )

    predictions = []
    tta_logs: list[dict[str, float | int]] = []
    patch_size = int(config.model_kwargs["patch_size"])

    for batch_index, (batch_x, _, batch_metadata) in enumerate(loader):
        batch_x = batch_x.to(device)
        batch_metadata = _metadata_to_device(batch_metadata, device)

        adapter_state = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }
        optimizer = torch.optim.AdamW(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            lr=tta_lr,
            weight_decay=tta_weight_decay,
        )

        tta_metadata = dict(batch_metadata)
        tta_metadata["fut_times"] = batch_metadata["hist_times"]

        model.eval()
        for step_index in range(steps):
            optimizer.zero_grad(set_to_none=True)
            pixel_mask = build_pixel_mask(
                batch_x,
                patch_size=patch_size,
                mask_ratio=mask_ratio,
                seed=seed + batch_index * 100 + step_index,
            )
            x_masked, effective_mask = apply_history_mask(batch_x, pixel_mask)
            outputs = model(x_masked, tta_metadata)
            recon = outputs["prediction"]
            target_disp = batch_x[:, :, 0:1]
            loss = masked_history_recon_loss(recon, target_disp, effective_mask)
            loss.backward()
            optimizer.step()
            tta_logs.append(
                {
                    "batch_index": batch_index,
                    "step": step_index + 1,
                    "loss": float(loss.detach().item()),
                    "mask_ratio": float(mask_ratio),
                    "tta_lr": float(tta_lr),
                }
            )

        model.eval()
        with torch.no_grad():
            outputs = model(batch_x, batch_metadata)
            predictions.append(outputs["prediction"].detach().cpu().numpy())

        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if parameter.requires_grad:
                    parameter.copy_(adapter_state[name])

    y_pred = np.concatenate(predictions, axis=0)
    metrics = compute_forecast_metrics(split.Y, y_pred, inverse_transform=dataset.inverse_transform_disp)
    save_numpy(run_dir / "pred_test.npy", y_pred.astype(np.float32))
    write_json(run_dir / "metrics_test.json", metrics)
    write_json(run_dir / "tta_log.json", {"steps": steps, "mask_ratio": mask_ratio, "logs": tta_logs})
    return {
        "metrics_test": metrics,
        "num_test_samples": int(split.X.shape[0]),
        "tta_logs": tta_logs,
    }


def main() -> None:
    args = build_parser().parse_args()
    set_reproducibility(args.seed, deterministic=True)

    steps_list = parse_int_list(args.steps_list)
    mask_ratios = parse_float_list(args.mask_ratios)
    device = torch.device(args.device)
    experiments_root = ensure_dir(args.experiments_root)

    anchor_metrics = json.loads(args.anchor_metrics.read_text(encoding="utf-8"))
    adapter_metrics = json.loads(args.adapter_metrics.read_text(encoding="utf-8"))

    summary: list[dict[str, object]] = []

    for steps in steps_list:
        for mask_ratio in mask_ratios:
            tag = f"apt_tta_adapter_steps{steps}_mr{str(mask_ratio).replace('.', '')}"
            run_dir = ensure_dir(experiments_root / tag)
            result = run_tta_for_loader(
                model_name=args.model,
                checkpoint_path=args.checkpoint,
                dataset_root=args.dataset_root,
                dataset_variant=args.dataset_variant,
                batch_size=args.batch_size,
                steps=steps,
                mask_ratio=mask_ratio,
                tta_lr=args.tta_lr,
                tta_weight_decay=args.tta_weight_decay,
                seed=args.seed,
                device=device,
                run_dir=run_dir,
            )
            metrics = result["metrics_test"]
            mean_tta_loss = float(np.mean([row["loss"] for row in result["tta_logs"]])) if result["tta_logs"] else 0.0
            summary.append(
                {
                    "tag": tag,
                    "steps": steps,
                    "mask_ratio": mask_ratio,
                    "tta_lr": args.tta_lr,
                    "rmse": float(metrics["rmse"]),
                    "mae": float(metrics["mae"]),
                    "r2": float(metrics["r2"]),
                    "rmse_t+10": float(metrics["rmse_t+10"]),
                    "mean_tta_loss": mean_tta_loss,
                    "experiment_dir": str(run_dir),
                }
            )

    summary = sorted(summary, key=lambda row: (row["rmse"], row["rmse_t+10"]))
    best = summary[0]
    payload = {
        "anchor_metrics": anchor_metrics,
        "adapter_metrics": adapter_metrics,
        "runs": summary,
        "best_run": best,
        "checkpoint": str(args.checkpoint.resolve()),
        "dataset_root": str(args.dataset_root.resolve()),
        "dataset_variant": args.dataset_variant,
    }
    write_json(experiments_root / "round10b_summary.json", payload)

    lines = [
        "# Ireland-wide Round 10-B",
        "",
        "## Setup",
        "",
        f"- Base model: `{args.model}`",
        f"- Checkpoint: `{args.checkpoint.resolve()}`",
        f"- Dataset: `{args.dataset_variant}`",
        f"- TTA objective: masked history reconstruction via `fut_times = hist_times`",
        f"- Trainable parameters at test time: `decoder_adapter` only",
        "",
        "## Reference",
        "",
        f"- Nationwide anchor: RMSE `{anchor_metrics['rmse']:.6f}`, R2 `{anchor_metrics['r2']:.6f}`, RMSE@t+10 `{anchor_metrics['rmse_t+10']:.6f}`",
        f"- Adapter without TTA: RMSE `{adapter_metrics['rmse']:.6f}`, R2 `{adapter_metrics['r2']:.6f}`, RMSE@t+10 `{adapter_metrics['rmse_t+10']:.6f}`",
        "",
        "## TTA Runs",
        "",
        "| Variant | Steps | Mask ratio | RMSE | MAE | R2 | RMSE@t+10 | Mean TTA loss |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary:
        lines.append(
            f"| `{row['tag']}` | {row['steps']} | {row['mask_ratio']:.2f} | {row['rmse']:.6f} | {row['mae']:.6f} | {row['r2']:.6f} | {row['rmse_t+10']:.6f} | {row['mean_tta_loss']:.6f} |"
        )
    lines.extend(
        [
            "",
            "## Best Run",
            "",
            f"- `{best['tag']}`",
            f"- RMSE `{best['rmse']:.6f}`",
            f"- R2 `{best['r2']:.6f}`",
            f"- RMSE@t+10 `{best['rmse_t+10']:.6f}`",
        ]
    )
    (experiments_root / "round10b_summary.md").write_text("\n".join(lines), encoding="utf-8")

    print(json.dumps(payload["best_run"], indent=2))


if __name__ == "__main__":
    main()
