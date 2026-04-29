from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np

from baseline_TASE.config import DatasetConfig
from baseline_TASE.data import load_causal_dataset
from baseline_TASE.metrics import compute_forecast_metrics
from baseline_TASE.registry import build_default_experiment_config
from baseline_TASE.training import predict_deep_model
from baseline_TASE.utils import ensure_dir, save_numpy, write_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Search lightweight prediction ensembles for nationwide APT.")
    parser.add_argument("--dataset-root", type=Path, default=Path(r"C:\Users\Jupyter\Desktop\TAES2026\data\processed\ireland_multitile_u_joint_e32n34"))
    parser.add_argument("--dataset-variant", type=str, default="joint_6ch_time_mask")
    parser.add_argument("--experiments-root", type=Path, default=Path(r"C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_ensemble"))
    parser.add_argument("--run-name", type=str, default="nationwide_apt_pairwise_ensemble")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", type=str, default="cuda")
    return parser


def score_metrics(metrics: dict[str, float | list[float]], alpha: float = 0.30) -> float:
    return float(metrics["rmse"]) + alpha * float(metrics["rmse_t+10"])


def predict_split(
    checkpoint_path: Path,
    X: np.ndarray,
    metadata: dict[str, np.ndarray],
    config,
) -> np.ndarray:
    return predict_deep_model(
        X=X,
        checkpoint_path=checkpoint_path,
        config=config,
        metadata=metadata,
        return_aux=False,
    )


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

    candidates = {
        "joint_anchor": Path(r"C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_joint\apt_multiscale_decoder_p4_ireland_u_6ch\best_model.pth"),
        "adapter": Path(r"C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_round8\apt_multiscale_adapter_p4_ireland_u_6ch\best_model.pth"),
        "film": Path(r"C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_round8\apt_multiscale_film_p4_ireland_u_6ch\best_model.pth"),
        "finetune_lr2e5": Path(r"C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_finetune_lr2e5\apt_multiscale_decoder_p4_ireland_u_6ch\best_model.pth"),
    }

    val_predictions: dict[str, np.ndarray] = {}
    test_predictions: dict[str, np.ndarray] = {}
    single_metrics: dict[str, dict[str, dict[str, float | list[float]]]] = {}

    for name, checkpoint_path in candidates.items():
        y_val = predict_split(checkpoint_path, dataset.val.X, val_metadata, config)
        y_test = predict_split(checkpoint_path, dataset.test.X, test_metadata, config)
        val_predictions[name] = y_val
        test_predictions[name] = y_test
        single_metrics[name] = {
            "val": compute_forecast_metrics(dataset.val.Y, y_val, inverse_transform=dataset.inverse_transform_disp),
            "test": compute_forecast_metrics(dataset.test.Y, y_test, inverse_transform=dataset.inverse_transform_disp),
        }

    results: list[dict[str, object]] = []
    weight_grid = [round(step / 10.0, 1) for step in range(1, 10)]
    for name_a, name_b in itertools.combinations(candidates.keys(), 2):
        for weight_a in weight_grid:
            weight_b = round(1.0 - weight_a, 1)
            y_val = weight_a * val_predictions[name_a] + weight_b * val_predictions[name_b]
            y_test = weight_a * test_predictions[name_a] + weight_b * test_predictions[name_b]
            metrics_val = compute_forecast_metrics(dataset.val.Y, y_val, inverse_transform=dataset.inverse_transform_disp)
            metrics_test = compute_forecast_metrics(dataset.test.Y, y_test, inverse_transform=dataset.inverse_transform_disp)
            results.append(
                {
                    "members": [name_a, name_b],
                    "weights": [weight_a, weight_b],
                    "val_metrics": metrics_val,
                    "test_metrics": metrics_test,
                    "val_score": score_metrics(metrics_val),
                }
            )

    results.sort(key=lambda item: float(item["val_score"]))
    best_result = results[0]

    best_members = best_result["members"]
    best_weights = best_result["weights"]
    best_test_prediction = best_weights[0] * test_predictions[best_members[0]] + best_weights[1] * test_predictions[best_members[1]]
    save_numpy(experiment_dir / "pred_test.npy", best_test_prediction.astype(np.float32))

    payload = {
        "single_metrics": single_metrics,
        "best_pairwise_ensemble": best_result,
        "top5_pairwise_ensembles": results[:5],
    }
    write_json(experiment_dir / "ensemble_results.json", payload)

    lines = [
        "# Nationwide APT Pairwise Prediction Ensemble",
        "",
        "## Singles",
        "",
        "| Model | Val RMSE | Val RMSE@t+10 | Test RMSE | Test MAE | Test R2 | Test RMSE@t+10 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, metrics_bundle in single_metrics.items():
        val_metrics = metrics_bundle["val"]
        test_metrics = metrics_bundle["test"]
        lines.append(
            f"| {name} | {float(val_metrics['rmse']):.6f} | {float(val_metrics['rmse_t+10']):.6f} | "
            f"{float(test_metrics['rmse']):.6f} | {float(test_metrics['mae']):.6f} | {float(test_metrics['r2']):.6f} | {float(test_metrics['rmse_t+10']):.6f} |"
        )

    lines.extend(
        [
            "",
            "## Best Pairwise Ensemble",
            "",
            f"- Members: `{best_members[0]}` + `{best_members[1]}`",
            f"- Weights: `{best_weights[0]:.1f} / {best_weights[1]:.1f}`",
            f"- Validation score (`RMSE + 0.30 * RMSE@t+10`): `{float(best_result['val_score']):.6f}`",
            f"- Test RMSE: `{float(best_result['test_metrics']['rmse']):.6f}`",
            f"- Test MAE: `{float(best_result['test_metrics']['mae']):.6f}`",
            f"- Test R2: `{float(best_result['test_metrics']['r2']):.6f}`",
            f"- Test RMSE@t+10: `{float(best_result['test_metrics']['rmse_t+10']):.6f}`",
            "",
            "## Top 5 Pairwise Ensembles",
            "",
            "| Members | Weights | Val Score | Test RMSE | Test RMSE@t+10 |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
    )
    for item in results[:5]:
        members = " + ".join(item["members"])
        weights = " / ".join(f"{weight:.1f}" for weight in item["weights"])
        lines.append(
            f"| {members} | {weights} | {float(item['val_score']):.6f} | {float(item['test_metrics']['rmse']):.6f} | {float(item['test_metrics']['rmse_t+10']):.6f} |"
        )

    (experiment_dir / "ensemble_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved ensemble search to: {experiment_dir}")
    print(f"Best pairwise ensemble: {best_members} with weights {best_weights}")
    print(f"Best test RMSE: {float(best_result['test_metrics']['rmse']):.6f}")


if __name__ == "__main__":
    main()
