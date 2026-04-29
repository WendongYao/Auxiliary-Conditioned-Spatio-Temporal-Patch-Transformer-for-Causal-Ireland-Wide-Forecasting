from __future__ import annotations

import argparse
from pathlib import Path

import torch

from baseline_TASE.config import DatasetConfig
from baseline_TASE.data import load_causal_dataset
from baseline_TASE.metrics import compute_forecast_metrics
from baseline_TASE.registry import build_default_experiment_config, create_deep_model
from baseline_TASE.training import predict_deep_model
from baseline_TASE.utils import ensure_dir, save_numpy, write_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Pairwise model soup for nationwide APT checkpoints with matching architecture.")
    parser.add_argument("--dataset-root", type=Path, default=Path(r"C:\Users\Jupyter\Desktop\TAES2026\data\processed\ireland_multitile_u_joint_e32n34"))
    parser.add_argument("--dataset-variant", type=str, default="joint_6ch_time_mask")
    parser.add_argument("--experiments-root", type=Path, default=Path(r"C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_soup"))
    parser.add_argument("--run-name", type=str, default="nationwide_anchor_finetune_pairwise_soup")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", type=str, default="cuda")
    return parser


def score_metrics(metrics: dict[str, float | list[float]], alpha: float = 0.30) -> float:
    return float(metrics["rmse"]) + alpha * float(metrics["rmse_t+10"])


def main() -> None:
    args = build_parser().parse_args()
    experiment_dir = ensure_dir(args.experiments_root / args.run_name)

    dataset = load_causal_dataset(
        root=DatasetConfig(root=args.dataset_root, variant=args.dataset_variant).resolved_root(),
        variant=args.dataset_variant,
        load_raw_disp_maps=False,
    )
    config = build_default_experiment_config("apt_multiscale_decoder_p4_ireland_u_6ch")
    config.dataset.root = args.dataset_root
    config.dataset.variant = args.dataset_variant
    config.training.batch_size = args.batch_size
    config.training.device = args.device

    val_metadata = dataset.build_time_metadata(dataset.val.origins)
    val_metadata.update(dataset.val.sample_metadata)
    test_metadata = dataset.build_time_metadata(dataset.test.origins)
    test_metadata.update(dataset.test.sample_metadata)

    ckpt_anchor_path = Path(r"C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_joint\apt_multiscale_decoder_p4_ireland_u_6ch\best_model.pth")
    ckpt_ft_path = Path(r"C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_finetune_lr2e5\apt_multiscale_decoder_p4_ireland_u_6ch\best_model.pth")
    ckpt_anchor = torch.load(ckpt_anchor_path, map_location="cpu")
    ckpt_ft = torch.load(ckpt_ft_path, map_location="cpu")

    results: list[dict[str, object]] = []
    for weight_anchor in [round(step / 10.0, 1) for step in range(1, 10)]:
        weight_ft = round(1.0 - weight_anchor, 1)
        model = create_deep_model(
            ckpt_anchor["model_name"],
            input_channels=int(ckpt_anchor["input_channels"]),
            image_size=tuple(ckpt_anchor["image_size"]),
            input_len=int(ckpt_anchor["input_len"]),
            output_len=int(ckpt_anchor["output_len"]),
            model_kwargs=ckpt_anchor["model_kwargs"],
        )
        soup_state = {}
        for key, value in ckpt_anchor["state_dict"].items():
            soup_state[key] = value * weight_anchor + ckpt_ft["state_dict"][key] * weight_ft
        model.load_state_dict(soup_state)

        tmp_checkpoint = experiment_dir / f"soup_w{int(weight_anchor*10)}{int(weight_ft*10)}.pth"
        torch.save(
            {
                "state_dict": model.state_dict(),
                "model_name": ckpt_anchor["model_name"],
                "model_kwargs": ckpt_anchor["model_kwargs"],
                "input_channels": ckpt_anchor["input_channels"],
                "input_len": ckpt_anchor["input_len"],
                "output_len": ckpt_anchor["output_len"],
                "image_size": ckpt_anchor["image_size"],
            },
            tmp_checkpoint,
        )

        y_val = predict_deep_model(dataset.val.X, tmp_checkpoint, config, metadata=val_metadata)
        y_test = predict_deep_model(dataset.test.X, tmp_checkpoint, config, metadata=test_metadata)
        metrics_val = compute_forecast_metrics(dataset.val.Y, y_val, inverse_transform=dataset.inverse_transform_disp)
        metrics_test = compute_forecast_metrics(dataset.test.Y, y_test, inverse_transform=dataset.inverse_transform_disp)
        results.append(
            {
                "weights": [weight_anchor, weight_ft],
                "val_metrics": metrics_val,
                "test_metrics": metrics_test,
                "val_score": score_metrics(metrics_val),
                "checkpoint": str(tmp_checkpoint),
            }
        )

    results.sort(key=lambda item: float(item["val_score"]))
    best_result = results[0]
    best_checkpoint = Path(str(best_result["checkpoint"]))
    final_checkpoint = experiment_dir / "best_model_soup.pth"
    if best_checkpoint != final_checkpoint:
        final_checkpoint.write_bytes(best_checkpoint.read_bytes())

    best_prediction = predict_deep_model(dataset.test.X, final_checkpoint, config, metadata=test_metadata)
    save_numpy(experiment_dir / "pred_test.npy", best_prediction.astype("float32"))
    write_json(experiment_dir / "soup_results.json", {"best": best_result, "all_results": results})

    lines = [
        "# Nationwide Pairwise Model Soup",
        "",
        f"- Anchor checkpoint: `{ckpt_anchor_path}`",
        f"- Fine-tune checkpoint: `{ckpt_ft_path}`",
        "",
        "## Best Soup",
        "",
        f"- Weights: `{best_result['weights'][0]:.1f} / {best_result['weights'][1]:.1f}`",
        f"- Val score (`RMSE + 0.30 * RMSE@t+10`): `{float(best_result['val_score']):.6f}`",
        f"- Test RMSE: `{float(best_result['test_metrics']['rmse']):.6f}`",
        f"- Test MAE: `{float(best_result['test_metrics']['mae']):.6f}`",
        f"- Test R2: `{float(best_result['test_metrics']['r2']):.6f}`",
        f"- Test RMSE@t+10: `{float(best_result['test_metrics']['rmse_t+10']):.6f}`",
        "",
        "## All Pairwise Soups",
        "",
        "| Weights (anchor / fine-tune) | Val Score | Test RMSE | Test RMSE@t+10 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for item in results:
        lines.append(
            f"| {item['weights'][0]:.1f} / {item['weights'][1]:.1f} | {float(item['val_score']):.6f} | {float(item['test_metrics']['rmse']):.6f} | {float(item['test_metrics']['rmse_t+10']):.6f} |"
        )
    (experiment_dir / "soup_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved soup search to: {experiment_dir}")
    print(f"Best soup weights: {best_result['weights']}")
    print(f"Best test RMSE: {float(best_result['test_metrics']['rmse']):.6f}")


if __name__ == "__main__":
    main()
