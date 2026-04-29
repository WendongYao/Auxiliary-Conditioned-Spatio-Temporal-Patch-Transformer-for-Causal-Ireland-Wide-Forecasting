from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

from baseline_TASE.config import DatasetConfig
from baseline_TASE.data import load_causal_dataset
from baseline_TASE.models.deep_models import APTRound5ForecastTransformer
from baseline_TASE.registry import build_default_experiment_config
from baseline_TASE.training import _build_scheduler, _metadata_to_device
from baseline_TASE.utils import ensure_dir, set_reproducibility, write_csv, write_json


class MaskedPretrainDataset(Dataset):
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


class APTMaskedReconstructionPretrainer(nn.Module):
    def __init__(
        self,
        input_channels: int,
        image_size: tuple[int, int],
        input_len: int,
        patch_size: int = 4,
        dim: int = 512,
        depth: int = 6,
        heads: int = 8,
        mlp_dim: int = 512,
        window_t: int = 2,
        window_h: int = 2,
        window_w: int = 2,
        use_shifted_windows: bool = True,
        dropout: float = 0.1,
        adaptive_graph: bool = True,
        adaptive_graph_dim: int = 32,
        static_graph_strength: float = 0.5,
        adaptive_graph_strength: float = 0.25,
        temporal_dilations: tuple[int, ...] = (1, 2, 4),
        use_tile_embedding: bool = True,
        num_tiles: int = 18,
        mask_ratio: float = 0.75,
        reconstruct_channel_index: int = 0,
        reconstruction_mode: str = "single",
    ):
        super().__init__()
        self.mask_ratio = mask_ratio
        self.reconstruct_channel_index = reconstruct_channel_index
        self.reconstruction_mode = reconstruction_mode
        if reconstruction_mode not in {"single", "multiscale"}:
            raise ValueError(f"Unsupported reconstruction_mode: {reconstruction_mode}")
        self.backbone = APTRound5ForecastTransformer(
            input_channels=input_channels,
            image_size=image_size,
            input_len=input_len,
            output_len=input_len,
            patch_size=patch_size,
            dim=dim,
            depth=depth,
            heads=heads,
            mlp_dim=mlp_dim,
            window_t=window_t,
            window_h=window_h,
            window_w=window_w,
            use_shifted_windows=use_shifted_windows,
            dropout=dropout,
            adaptive_graph=adaptive_graph,
            adaptive_graph_dim=adaptive_graph_dim,
            static_graph_strength=static_graph_strength,
            adaptive_graph_strength=adaptive_graph_strength,
            temporal_dilations=temporal_dilations,
            decoder_mode="multiscale",
            use_self_refinement=False,
            use_conv_stem=False,
            use_deep_supervision=reconstruction_mode == "multiscale",
            use_tile_embedding=use_tile_embedding,
            num_tiles=num_tiles,
        )
        self.patch_size = patch_size
        self.height, self.width = image_size
        self.mask_token = nn.Parameter(torch.zeros(1, 1, 1, 1, dim))
        if reconstruction_mode == "single":
            self.reconstruction_head = nn.Sequential(
                nn.LayerNorm(dim),
                nn.Linear(dim, patch_size * patch_size),
            )
        nn.init.normal_(self.mask_token, std=0.02)

    def _sample_mask(self, tokens: torch.Tensor, mask_ratio: float) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, steps, patch_rows, patch_cols, dim = tokens.shape
        token_count = steps * patch_rows * patch_cols
        len_keep = max(1, int(token_count * (1.0 - mask_ratio)))

        flat_tokens = tokens.reshape(batch_size, token_count, dim)
        noise = torch.rand(batch_size, token_count, device=tokens.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_mask = ids_shuffle[:, len_keep:]

        mask = torch.zeros(batch_size, token_count, device=tokens.device, dtype=tokens.dtype)
        mask.scatter_(1, ids_mask, 1.0)
        mask_grid = mask.reshape(batch_size, steps, patch_rows, patch_cols)

        masked_tokens = tokens.clone()
        masked_tokens = masked_tokens * (1.0 - mask_grid.unsqueeze(-1)) + self.mask_token * mask_grid.unsqueeze(-1)
        return masked_tokens, mask_grid

    def _expand_mask_to_pixels(self, mask_grid: torch.Tensor) -> torch.Tensor:
        mask_image = mask_grid.repeat_interleave(self.patch_size, dim=2).repeat_interleave(self.patch_size, dim=3)
        return mask_image.unsqueeze(2)

    def _unpatchify_disp_patches(self, patches: torch.Tensor) -> torch.Tensor:
        batch_size, steps, num_patches, patch_dim = patches.shape
        patch_rows = self.backbone.num_patch_rows
        patch_cols = self.backbone.num_patch_cols
        x = patches.reshape(
            batch_size,
            steps,
            patch_rows,
            patch_cols,
            self.patch_size,
            self.patch_size,
            1,
        )
        x = x.permute(0, 1, 6, 2, 4, 3, 5)
        return x.reshape(batch_size, steps, 1, self.height, self.width)

    def _decode_multiscale_reconstruction(
        self,
        x_input: torch.Tensor,
        future_tokens: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[float]]:
        batch_size, steps, channels, _, _ = x_input.shape
        low_skip = self.backbone.low_skip_extractor(x_input.reshape(batch_size * steps, channels, self.height, self.width))
        mid_skip = self.backbone.mid_skip_extractor(low_skip)
        feat_s3 = future_tokens.reshape(batch_size * steps, self.backbone.num_patch_rows, self.backbone.num_patch_cols, -1).permute(0, 3, 1, 2)
        y_main, aux_predictions, aux_weights = self.backbone.multiscale_decoder(
            feat_s1=low_skip,
            feat_s2=mid_skip,
            feat_s3=feat_s3,
        )
        y_main = y_main.reshape(batch_size, steps, 1, self.height, self.width)
        aux_predictions = [
            aux_prediction.reshape(batch_size, steps, 1, self.height, self.width)
            for aux_prediction in aux_predictions
        ]
        return y_main, aux_predictions, aux_weights

    def forward(
        self,
        x: torch.Tensor,
        metadata: dict[str, torch.Tensor] | None = None,
        mask_ratio: float | None = None,
    ) -> dict[str, torch.Tensor]:
        ratio = self.mask_ratio if mask_ratio is None else mask_ratio
        embedded = self.backbone._embed_input(x)
        embedded = embedded + self.backbone.pos_embedding[:, : embedded.shape[1]]
        if self.backbone.use_tile_embedding:
            if metadata is None or "tile_index" not in metadata:
                raise ValueError("tile_index metadata is required when use_tile_embedding=True")
            tile_index = metadata["tile_index"].view(-1).long().clamp_min(0)
            tile_vec = self.backbone.tile_embedding(tile_index).view(-1, 1, 1, 1, embedded.shape[-1])
            embedded = embedded + tile_vec

        masked_tokens, mask_grid = self._sample_mask(embedded, ratio)
        graph_features = masked_tokens
        mid_feature = masked_tokens
        mid_index = max(len(self.backbone.blocks) // 2 - 1, 0)
        for layer_index, block in enumerate(self.backbone.blocks):
            graph_features = block(graph_features)
            if layer_index == mid_index:
                mid_feature = graph_features

        temporal_features = self.backbone.temporal_branch(masked_tokens)
        fusion = torch.cat([graph_features, temporal_features], dim=-1)
        gate = self.backbone.fusion_gate(fusion)
        fused = gate * graph_features + (1.0 - gate) * temporal_features

        batch_size = x.shape[0]
        future_tokens = fused.reshape(batch_size, self.backbone.output_len, self.backbone.num_patches, -1)
        aux_predictions: list[torch.Tensor] = []
        aux_weights: list[float] = []
        if self.reconstruction_mode == "multiscale":
            reconstruction, aux_predictions, aux_weights = self._decode_multiscale_reconstruction(x, future_tokens)
        else:
            reconstructed_patches = self.reconstruction_head(future_tokens)
            reconstruction = self._unpatchify_disp_patches(reconstructed_patches)
        target = x[:, :, self.reconstruct_channel_index : self.reconstruct_channel_index + 1]
        mask_image = self._expand_mask_to_pixels(mask_grid)
        outputs = {
            "prediction": reconstruction,
            "target": target,
            "mask_image": mask_image,
        }
        if aux_predictions:
            outputs["aux_predictions"] = aux_predictions
            outputs["aux_loss_weights"] = aux_weights
        return outputs


def masked_reconstruction_loss(prediction: torch.Tensor, target: torch.Tensor, mask_image: torch.Tensor) -> torch.Tensor:
    squared_error = (prediction - target) ** 2
    weighted = squared_error * mask_image
    return weighted.sum() / mask_image.sum().clamp_min(1.0)


def masked_multiscale_reconstruction_loss(outputs: dict[str, torch.Tensor]) -> torch.Tensor:
    loss = masked_reconstruction_loss(outputs["prediction"], outputs["target"], outputs["mask_image"])
    aux_predictions = outputs.get("aux_predictions", [])
    aux_weights = outputs.get("aux_loss_weights", [])
    for aux_prediction, aux_weight in zip(aux_predictions, aux_weights):
        loss = loss + float(aux_weight) * masked_reconstruction_loss(aux_prediction, outputs["target"], outputs["mask_image"])
    return loss


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Round 9 masked pretraining for Ireland-wide APT.")
    parser.add_argument("--dataset-root", type=Path, default=Path(r"C:\Users\Jupyter\Desktop\TAES2026\data\processed\ireland_multitile_u_joint_e32n34"))
    parser.add_argument("--dataset-variant", type=str, default="joint_6ch_time_mask")
    parser.add_argument("--experiments-root", type=Path, default=Path(r"C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_round9_pretrain"))
    parser.add_argument("--run-name", type=str, default="apt_masked_pretrain_mr075_disp")
    parser.add_argument("--mask-ratio", type=float, default=0.75)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-epochs", type=int, default=150)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--warmup-epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20260407)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--reconstruction-mode", type=str, default="single", choices=("single", "multiscale"))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    set_reproducibility(args.seed, deterministic=True)

    dataset = load_causal_dataset(
        root=DatasetConfig(root=args.dataset_root, variant=args.dataset_variant).resolved_root(),
        variant=args.dataset_variant,
        load_raw_disp_maps=False,
    )
    base_config = build_default_experiment_config("apt_multiscale_decoder_p4_ireland_u_6ch")
    model_kwargs = dict(base_config.model_kwargs)
    model_kwargs.pop("ridge_eps", None)
    for key in ["decoder_mode", "use_self_refinement", "use_tail_refinement", "use_conv_stem", "use_deep_supervision"]:
        model_kwargs.pop(key, None)

    experiment_dir = ensure_dir(args.experiments_root / args.run_name)
    write_json(
        experiment_dir / "config.json",
        {
            "run_name": args.run_name,
            "dataset_root": str(args.dataset_root),
            "dataset_variant": args.dataset_variant,
            "mask_ratio": args.mask_ratio,
            "batch_size": args.batch_size,
            "max_epochs": args.max_epochs,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "warmup_epochs": args.warmup_epochs,
            "patience": args.patience,
            "seed": args.seed,
            "device": args.device,
            "reconstruction_mode": args.reconstruction_mode,
            "model_kwargs": model_kwargs,
        },
    )

    train_loader = DataLoader(
        MaskedPretrainDataset(dataset.train.X, dataset.train.sample_metadata),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        MaskedPretrainDataset(dataset.val.X, dataset.val.sample_metadata),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = APTMaskedReconstructionPretrainer(
        input_channels=int(dataset.train.X.shape[2]),
        image_size=dataset.image_size,
        input_len=int(dataset.train.X.shape[1]),
        mask_ratio=args.mask_ratio,
        reconstruction_mode=args.reconstruction_mode,
        **model_kwargs,
    )
    device = torch.device(args.device)
    model = model.to(device)

    scheduler_config = build_default_experiment_config("apt_multiscale_decoder_p4_ireland_u_6ch")
    scheduler_config.training.learning_rate = args.learning_rate
    scheduler_config.training.weight_decay = args.weight_decay
    scheduler_config.training.max_epochs = args.max_epochs
    scheduler_config.training.scheduler_name = "warmup_cosine"
    scheduler_config.training.warmup_epochs = args.warmup_epochs
    scheduler_config.training.device = args.device

    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = _build_scheduler(optimizer, scheduler_config)

    best_checkpoint_path = experiment_dir / "best_model.pth"
    progress_log_path = experiment_dir / "progress.log"
    progress_log_path.write_text("", encoding="utf-8")
    best_val_loss = math.inf
    epochs_without_improvement = 0
    training_start = time.perf_counter()
    log_rows: list[dict[str, float | int]] = []

    for epoch in range(1, args.max_epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        train_loss_total = 0.0
        for batch_x, batch_metadata in train_loader:
            batch_x = batch_x.to(device)
            batch_metadata = _metadata_to_device(batch_metadata, device)
            outputs = model(batch_x, batch_metadata)
            loss = masked_multiscale_reconstruction_loss(outputs)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            train_loss_total += float(loss.item())

        avg_train_loss = train_loss_total / max(len(train_loader), 1)

        model.eval()
        val_loss_total = 0.0
        with torch.no_grad():
            for batch_x, batch_metadata in val_loader:
                batch_x = batch_x.to(device)
                batch_metadata = _metadata_to_device(batch_metadata, device)
                outputs = model(batch_x, batch_metadata)
                loss = masked_multiscale_reconstruction_loss(outputs)
                val_loss_total += float(loss.item())

        avg_val_loss = val_loss_total / max(len(val_loader), 1)
        if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(avg_val_loss)
        else:
            scheduler.step()

        epoch_duration = time.perf_counter() - epoch_start
        elapsed = time.perf_counter() - training_start
        avg_epoch_time = elapsed / epoch
        eta_seconds = avg_epoch_time * max(args.max_epochs - epoch, 0)
        current_lr = float(optimizer.param_groups[0]["lr"])
        message = (
            f"[Epoch {epoch}/{args.max_epochs}] train={avg_train_loss:.6f} "
            f"val={avg_val_loss:.6f} lr={current_lr:.6e} "
            f"epoch_time={epoch_duration:.1f}s elapsed={elapsed/60.0:.1f}m eta={eta_seconds/60.0:.1f}m"
        )
        print(message, flush=True)
        with progress_log_path.open("a", encoding="utf-8") as handle:
            handle.write(message + "\n")
        log_rows.append(
            {
                "epoch": epoch,
                "train_loss": avg_train_loss,
                "val_loss": avg_val_loss,
                "learning_rate": current_lr,
                "epoch_seconds": epoch_duration,
                "elapsed_seconds": elapsed,
                "eta_seconds": eta_seconds,
            }
        )

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            epochs_without_improvement = 0
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "epoch": epoch,
                    "best_val_loss": best_val_loss,
                    "model_name": "apt_masked_pretrain_mr",
                    "model_kwargs": model_kwargs,
                    "input_channels": int(dataset.train.X.shape[2]),
                    "input_len": int(dataset.train.X.shape[1]),
                    "output_len": int(dataset.train.X.shape[1]),
                    "image_size": dataset.image_size,
                    "mask_ratio": args.mask_ratio,
                },
                best_checkpoint_path,
            )
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= args.patience:
            stop_message = f"Early stopping triggered at epoch {epoch} after {epochs_without_improvement} epochs without improvement."
            print(stop_message, flush=True)
            with progress_log_path.open("a", encoding="utf-8") as handle:
                handle.write(stop_message + "\n")
            break

    if epochs_without_improvement < args.patience:
        finish_message = f"Training finished at epoch {len(log_rows)} without early stopping."
        print(finish_message, flush=True)
        with progress_log_path.open("a", encoding="utf-8") as handle:
            handle.write(finish_message + "\n")

    write_csv(experiment_dir / "train_log.csv", log_rows)
    print(f"Saved outputs to: {experiment_dir}")
    print(f"Best checkpoint: {best_checkpoint_path}")
    print(f"Best validation loss: {best_val_loss:.6f}")


if __name__ == "__main__":
    main()
