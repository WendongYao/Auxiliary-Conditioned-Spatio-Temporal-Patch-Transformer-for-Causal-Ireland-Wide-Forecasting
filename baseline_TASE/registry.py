from __future__ import annotations

import json
import re

from .config import DatasetConfig, ExperimentConfig, TrainingConfig
from .constants import MODEL_DISPLAY_NAMES, PROJECT_ROOT
from .models import (
    APTHierarchicalLocalTransformer,
    APTGraphBiasLocalTransformer,
    APTGraphBiasTCNLocalTransformer,
    APTGraphMPHybridLocalTransformer,
    APTRound5ForecastTransformer,
    APTRound7ForecastTransformer,
    APTLocalTransformer,
    APTResidualForecaster,
    APTTransformer,
    ACSTAEformer,
    ACSTGCN,
    CNNLSTMForecaster,
    ConvLSTMForecaster,
)
from .rule_based import create_rule_baseline


def _load_ireland_tile_coord_table() -> list[list[float]]:
    tile_labels_path = PROJECT_ROOT / "data" / "processed" / "ireland_multitile_u_joint_e32n34" / "metadata" / "tile_labels.json"
    labels = json.loads(tile_labels_path.read_text(encoding="utf-8"))
    coords: list[tuple[float, float]] = []
    pattern = re.compile(r"E(\d+)N(\d+)")
    for label in labels:
        match = pattern.fullmatch(label)
        if match is None:
            raise ValueError(f"Unsupported tile label format: {label}")
        coords.append((float(match.group(1)), float(match.group(2))))
    coord_array = [(x, y) for x, y in coords]
    xs = [x for x, _ in coord_array]
    ys = [y for _, y in coord_array]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    normalized = []
    for x, y in coord_array:
        norm_x = 0.0 if x_max == x_min else (x - x_min) / (x_max - x_min)
        norm_y = 0.0 if y_max == y_min else (y - y_min) / (y_max - y_min)
        normalized.append([norm_x, norm_y])
    return normalized


def build_default_experiment_config(model_name: str) -> ExperimentConfig:
    training = TrainingConfig()
    model_kwargs: dict[str, object] = {}
    notes = ""

    if model_name == "cnn_lstm_5ch":
        training.batch_size = 16
        training.max_epochs = 500
        model_kwargs = {"hidden_dim": 512}
    elif model_name == "convlstm_5ch":
        training.batch_size = 16
        training.max_epochs = 500
        model_kwargs = {"hidden_dim": 128, "num_layers": 3}
    elif model_name == "ac_stgcn_5ch":
        training.batch_size = 8
        training.max_epochs = 500
        training.learning_rate = 1e-3
        model_kwargs = {"block1_channels": 64, "block2_channels": 16}
    elif model_name == "ac_staeformer_5ch":
        training.batch_size = 4
        training.max_epochs = 500
        training.learning_rate = 1e-5
        training.weight_decay = 1e-4
        model_kwargs = {
            "input_embedding_dim": 32,
            "spatial_embedding_dim": 16,
            "adaptive_embedding_dim": 16,
            "feed_forward_dim": 128,
            "num_heads": 1,
            "num_layers": 1,
            "dropout": 0.1,
            "use_mixed_proj": True,
        }
        notes = "Legacy checkpoint provenance should not be reused; retrain under this project."
    elif model_name == "apt_5ch_main":
        training.batch_size = 16
        training.max_epochs = 500
        model_kwargs = {
            "patch_size": 8,
            "dim": 512,
            "depth": 6,
            "heads": 8,
            "mlp_dim": 512,
        }
    elif model_name == "apt_res_5ch":
        training.batch_size = 16
        training.max_epochs = 500
        model_kwargs = {
            "patch_size": 8,
            "dim": 512,
            "depth": 6,
            "heads": 8,
            "mlp_dim": 512,
            "ridge_eps": 1e-6,
        }
        notes = "Deterministic linear extrapolation base forecast plus global APT residual modeling."
    elif model_name == "apt_local_5ch":
        training.batch_size = 8
        training.max_epochs = 500
        model_kwargs = {
            "patch_size": 8,
            "dim": 512,
            "depth": 6,
            "heads": 8,
            "mlp_dim": 512,
            "window_t": 2,
            "window_h": 2,
            "window_w": 2,
            "use_shifted_windows": False,
            "dropout": 0.1,
        }
        notes = "Local spatio-temporal window attention without explicit linear base forecast."
    elif model_name == "apt_res_local_5ch":
        training.batch_size = 8
        training.max_epochs = 500
        model_kwargs = {
            "patch_size": 8,
            "dim": 512,
            "depth": 6,
            "heads": 8,
            "mlp_dim": 512,
            "window_t": 2,
            "window_h": 2,
            "window_w": 2,
            "use_shifted_windows": False,
            "dropout": 0.1,
            "ridge_eps": 1e-6,
        }
        notes = "Deterministic linear extrapolation base forecast plus local spatio-temporal residual attention."
    elif model_name == "apt_res_local_shifted_p8_5ch":
        training.batch_size = 8
        training.max_epochs = 500
        model_kwargs = {
            "patch_size": 8,
            "dim": 512,
            "depth": 6,
            "heads": 8,
            "mlp_dim": 512,
            "window_t": 2,
            "window_h": 2,
            "window_w": 2,
            "use_shifted_windows": True,
            "dropout": 0.1,
            "ridge_eps": 1e-6,
        }
        notes = "Round-2 APT-Res-Local with shifted spatio-temporal windows and patch size 8."
    elif model_name == "apt_res_local_shifted_p4_5ch":
        training.batch_size = 4
        training.max_epochs = 500
        model_kwargs = {
            "patch_size": 4,
            "dim": 512,
            "depth": 6,
            "heads": 8,
            "mlp_dim": 512,
            "window_t": 2,
            "window_h": 2,
            "window_w": 2,
            "use_shifted_windows": True,
            "dropout": 0.1,
            "ridge_eps": 1e-6,
        }
        notes = "Round-2 APT-Res-Local with shifted windows and finer patch size 4."
    elif model_name == "apt_res_local_shifted_p16_5ch":
        training.batch_size = 8
        training.max_epochs = 500
        model_kwargs = {
            "patch_size": 16,
            "dim": 512,
            "depth": 6,
            "heads": 8,
            "mlp_dim": 512,
            "window_t": 2,
            "window_h": 2,
            "window_w": 2,
            "use_shifted_windows": True,
            "dropout": 0.1,
            "ridge_eps": 1e-6,
        }
        notes = "Round-2 APT-Res-Local with shifted windows and coarser patch size 16."
    elif model_name == "apt_res_local_hierpatch_5ch":
        training.batch_size = 4
        training.max_epochs = 500
        model_kwargs = {
            "base_patch_size": 4,
            "dim": 512,
            "depth": 6,
            "heads": 8,
            "mlp_dim": 512,
            "window_t": 2,
            "window_h": 2,
            "window_w": 2,
            "use_shifted_windows": True,
            "dropout": 0.1,
            "ridge_eps": 1e-6,
        }
        notes = "Round-2 APT-Res-Local with shifted windows and hierarchical patch merging."
    elif model_name == "apt_local_shifted_p4_5ch":
        training.batch_size = 4
        training.max_epochs = 500
        model_kwargs = {
            "patch_size": 4,
            "dim": 512,
            "depth": 6,
            "heads": 8,
            "mlp_dim": 512,
            "window_t": 2,
            "window_h": 2,
            "window_w": 2,
            "use_shifted_windows": True,
            "dropout": 0.1,
        }
        notes = "Minimal ablation: remove the linear base and keep shifted local P4 attention."
    elif model_name == "apt_res_local_p4_5ch":
        training.batch_size = 4
        training.max_epochs = 500
        model_kwargs = {
            "patch_size": 4,
            "dim": 512,
            "depth": 6,
            "heads": 8,
            "mlp_dim": 512,
            "window_t": 2,
            "window_h": 2,
            "window_w": 2,
            "use_shifted_windows": False,
            "dropout": 0.1,
            "ridge_eps": 1e-6,
        }
        notes = "Minimal ablation: keep the linear base but remove shifted windows at patch size 4."
    elif model_name == "apt_res_local_shifted_p4_6ch":
        training.batch_size = 4
        training.max_epochs = 500
        model_kwargs = {
            "patch_size": 4,
            "dim": 512,
            "depth": 6,
            "heads": 8,
            "mlp_dim": 512,
            "window_t": 2,
            "window_h": 2,
            "window_w": 2,
            "use_shifted_windows": True,
            "dropout": 0.1,
            "ridge_eps": 1e-6,
        }
        notes = "Minimal ablation: best shifted P4 residual model with seasonality-enabled 6-channel causal input."
    elif model_name == "apt_res_graphbias_static_p4_5ch":
        training.batch_size = 4
        training.max_epochs = 500
        model_kwargs = {
            "patch_size": 4,
            "dim": 512,
            "depth": 6,
            "heads": 8,
            "mlp_dim": 512,
            "window_t": 2,
            "window_h": 2,
            "window_w": 2,
            "use_shifted_windows": True,
            "dropout": 0.1,
            "adaptive_graph": False,
            "static_graph_strength": 0.5,
            "ridge_eps": 1e-6,
        }
        notes = "Round-3 graph-aware APT with static 8-neighbor patch-graph attention bias."
    elif model_name == "apt_res_graphbias_adaptive_p4_5ch":
        training.batch_size = 4
        training.max_epochs = 500
        model_kwargs = {
            "patch_size": 4,
            "dim": 512,
            "depth": 6,
            "heads": 8,
            "mlp_dim": 512,
            "window_t": 2,
            "window_h": 2,
            "window_w": 2,
            "use_shifted_windows": True,
            "dropout": 0.1,
            "adaptive_graph": True,
            "adaptive_graph_dim": 32,
            "static_graph_strength": 0.5,
            "adaptive_graph_strength": 0.25,
            "ridge_eps": 1e-6,
        }
        notes = "Round-3 graph-aware APT with static graph bias plus adaptive adjacency correction."
    elif model_name == "apt_res_graphbias_adaptive_tcn_p4_5ch":
        training.batch_size = 4
        training.max_epochs = 500
        model_kwargs = {
            "patch_size": 4,
            "dim": 512,
            "depth": 6,
            "heads": 8,
            "mlp_dim": 512,
            "window_t": 2,
            "window_h": 2,
            "window_w": 2,
            "use_shifted_windows": True,
            "dropout": 0.1,
            "adaptive_graph": True,
            "adaptive_graph_dim": 32,
            "static_graph_strength": 0.5,
            "adaptive_graph_strength": 0.25,
            "temporal_dilations": (1, 2, 4),
            "ridge_eps": 1e-6,
        }
        notes = "Round-3 adaptive graph-aware APT with an added dilated temporal convolution branch."
    elif model_name == "apt_res_graphbias_adaptive_revin_p4_5ch":
        training.batch_size = 4
        training.max_epochs = 500
        model_kwargs = {
            "patch_size": 4,
            "dim": 512,
            "depth": 6,
            "heads": 8,
            "mlp_dim": 512,
            "window_t": 2,
            "window_h": 2,
            "window_w": 2,
            "use_shifted_windows": True,
            "dropout": 0.1,
            "adaptive_graph": True,
            "adaptive_graph_dim": 32,
            "static_graph_strength": 0.5,
            "adaptive_graph_strength": 0.25,
            "ridge_eps": 1e-6,
            "use_revin": True,
            "revin_eps": 1e-5,
        }
        notes = "Round-3 adaptive graph-aware APT with lightweight RevIN on the displacement history channel."
    elif model_name == "apt_res_graphmp_p4_5ch":
        training.batch_size = 4
        training.max_epochs = 500
        model_kwargs = {
            "patch_size": 4,
            "dim": 512,
            "depth": 6,
            "heads": 8,
            "mlp_dim": 512,
            "window_t": 2,
            "window_h": 2,
            "window_w": 2,
            "use_shifted_windows": True,
            "dropout": 0.1,
            "adaptive_graph": True,
            "adaptive_graph_dim": 32,
            "static_graph_strength": 0.5,
            "adaptive_graph_strength": 0.25,
            "use_message_passing": True,
            "message_passing_layers": (1, 2, 3, 4),
            "message_passing_dropout": 0.1,
            "graph_topk": 16,
            "use_structural_encoding": False,
            "use_diffusion_tcn": False,
            "temporal_dilations": (1, 2, 4),
            "ridge_eps": 1e-6,
        }
        notes = "Round-4 single-seed screen: adaptive graph-bias anchor plus lightweight patch-graph message passing."
    elif model_name == "apt_res_graphmp_structenc_p4_5ch":
        training.batch_size = 4
        training.max_epochs = 500
        model_kwargs = {
            "patch_size": 4,
            "dim": 512,
            "depth": 6,
            "heads": 8,
            "mlp_dim": 512,
            "window_t": 2,
            "window_h": 2,
            "window_w": 2,
            "use_shifted_windows": True,
            "dropout": 0.1,
            "adaptive_graph": True,
            "adaptive_graph_dim": 32,
            "static_graph_strength": 0.5,
            "adaptive_graph_strength": 0.25,
            "use_message_passing": True,
            "message_passing_layers": (1, 2, 3, 4),
            "message_passing_dropout": 0.1,
            "graph_topk": 16,
            "use_structural_encoding": True,
            "max_spd_bucket": 8,
            "use_diffusion_tcn": False,
            "temporal_dilations": (1, 2, 4),
            "ridge_eps": 1e-6,
        }
        notes = "Round-4 single-seed screen: GraphMP plus degree/SPD structural encoding on the adaptive graph-aware anchor."
    elif model_name == "apt_res_diffgraphtcn_p4_5ch":
        training.batch_size = 4
        training.max_epochs = 500
        model_kwargs = {
            "patch_size": 4,
            "dim": 512,
            "depth": 6,
            "heads": 8,
            "mlp_dim": 512,
            "window_t": 2,
            "window_h": 2,
            "window_w": 2,
            "use_shifted_windows": True,
            "dropout": 0.1,
            "adaptive_graph": True,
            "adaptive_graph_dim": 32,
            "static_graph_strength": 0.5,
            "adaptive_graph_strength": 0.25,
            "use_message_passing": True,
            "message_passing_layers": (1, 2, 3, 4),
            "message_passing_dropout": 0.1,
            "graph_topk": 16,
            "use_structural_encoding": True,
            "max_spd_bucket": 8,
            "use_diffusion_tcn": True,
            "diffusion_steps": 2,
            "temporal_dilations": (1, 2, 4),
            "ridge_eps": 1e-6,
        }
        notes = "Round-4 single-seed screen: GraphMP + StructEnc with diffusion-graph temporal branch."
    elif model_name == "apt_horizon_query_p4_5ch":
        training.batch_size = 4
        training.max_epochs = 500
        model_kwargs = {
            "patch_size": 4,
            "dim": 512,
            "depth": 6,
            "heads": 8,
            "mlp_dim": 512,
            "window_t": 2,
            "window_h": 2,
            "window_w": 2,
            "use_shifted_windows": True,
            "dropout": 0.1,
            "adaptive_graph": True,
            "adaptive_graph_dim": 32,
            "static_graph_strength": 0.5,
            "adaptive_graph_strength": 0.25,
            "temporal_dilations": (1, 2, 4),
            "decoder_mode": "horizon_query",
            "use_self_refinement": False,
            "use_conv_stem": False,
            "query_decoder_layers": 2,
            "ridge_eps": 1e-6,
        }
        notes = "Round-5 single-seed screen: replace the direct decoder with a horizon-query decoder."
    elif model_name == "apt_horizon_query_refine_p4_5ch":
        training.batch_size = 4
        training.max_epochs = 500
        model_kwargs = {
            "patch_size": 4,
            "dim": 512,
            "depth": 6,
            "heads": 8,
            "mlp_dim": 512,
            "window_t": 2,
            "window_h": 2,
            "window_w": 2,
            "use_shifted_windows": True,
            "dropout": 0.1,
            "adaptive_graph": True,
            "adaptive_graph_dim": 32,
            "static_graph_strength": 0.5,
            "adaptive_graph_strength": 0.25,
            "temporal_dilations": (1, 2, 4),
            "decoder_mode": "horizon_query",
            "use_self_refinement": True,
            "use_conv_stem": False,
            "query_decoder_layers": 2,
            "refinement_tail_weight": 0.5,
            "stage1_loss_weight": 0.3,
            "ridge_eps": 1e-6,
        }
        notes = "Round-5 single-seed screen: horizon-query decoder plus lightweight self-refinement."
    elif model_name == "apt_multiscale_decoder_p4_5ch":
        training.batch_size = 4
        training.max_epochs = 500
        model_kwargs = {
            "patch_size": 4,
            "dim": 512,
            "depth": 6,
            "heads": 8,
            "mlp_dim": 512,
            "window_t": 2,
            "window_h": 2,
            "window_w": 2,
            "use_shifted_windows": True,
            "dropout": 0.1,
            "adaptive_graph": True,
            "adaptive_graph_dim": 32,
            "static_graph_strength": 0.5,
            "adaptive_graph_strength": 0.25,
            "temporal_dilations": (1, 2, 4),
            "decoder_mode": "multiscale",
            "use_self_refinement": False,
            "use_conv_stem": False,
            "ridge_eps": 1e-6,
        }
        notes = "Round-5 single-seed screen: multi-scale dense decoder on the current best encoder."
    elif model_name == "apt_multiscale_decoder_p4_ireland_u_6ch":
        training.batch_size = 16
        training.max_epochs = 500
        training.learning_rate = 1e-4
        training.scheduler_name = "warmup_cosine"
        training.warmup_epochs = 10
        training.patience = 50
        model_kwargs = {
            "patch_size": 4,
            "dim": 512,
            "depth": 6,
            "heads": 8,
            "mlp_dim": 512,
            "window_t": 2,
            "window_h": 2,
            "window_w": 2,
            "use_shifted_windows": True,
            "dropout": 0.1,
            "adaptive_graph": True,
            "adaptive_graph_dim": 32,
            "static_graph_strength": 0.5,
            "adaptive_graph_strength": 0.25,
            "temporal_dilations": (1, 2, 4),
            "decoder_mode": "multiscale",
            "use_self_refinement": False,
            "use_conv_stem": False,
            "use_tile_embedding": True,
            "num_tiles": 18,
            "ridge_eps": 1e-6,
        }
        notes = "Ireland-wide U-component multi-tile joint training with time-mask input and tile embedding."
    elif model_name == "apt_multiscale_decoder_p4_ireland_u_5ch_notimemask":
        training.batch_size = 16
        training.max_epochs = 500
        training.learning_rate = 1e-4
        training.scheduler_name = "warmup_cosine"
        training.warmup_epochs = 10
        training.patience = 50
        training.init_strict = False
        training.init_checkpoint_path = PROJECT_ROOT / "experiments_multitile_joint" / "apt_multiscale_decoder_p4_ireland_u_6ch" / "best_model.pth"
        model_kwargs = {
            "patch_size": 4,
            "dim": 512,
            "depth": 6,
            "heads": 8,
            "mlp_dim": 512,
            "window_t": 2,
            "window_h": 2,
            "window_w": 2,
            "use_shifted_windows": True,
            "dropout": 0.1,
            "adaptive_graph": True,
            "adaptive_graph_dim": 32,
            "static_graph_strength": 0.5,
            "adaptive_graph_strength": 0.25,
            "temporal_dilations": (1, 2, 4),
            "decoder_mode": "multiscale",
            "use_self_refinement": False,
            "use_conv_stem": False,
            "use_tile_embedding": True,
            "num_tiles": 18,
            "ridge_eps": 1e-6,
        }
        notes = "Closure ablation: Ireland-wide anchor without time_mask input, warm-started from the 6-channel checkpoint."
    elif model_name == "apt_multiscale_decoder_p4_ireland_u_6ch_notileemb":
        training.batch_size = 16
        training.max_epochs = 500
        training.learning_rate = 1e-4
        training.scheduler_name = "warmup_cosine"
        training.warmup_epochs = 10
        training.patience = 50
        training.init_strict = False
        training.init_checkpoint_path = PROJECT_ROOT / "experiments_multitile_joint" / "apt_multiscale_decoder_p4_ireland_u_6ch" / "best_model.pth"
        model_kwargs = {
            "patch_size": 4,
            "dim": 512,
            "depth": 6,
            "heads": 8,
            "mlp_dim": 512,
            "window_t": 2,
            "window_h": 2,
            "window_w": 2,
            "use_shifted_windows": True,
            "dropout": 0.1,
            "adaptive_graph": True,
            "adaptive_graph_dim": 32,
            "static_graph_strength": 0.5,
            "adaptive_graph_strength": 0.25,
            "temporal_dilations": (1, 2, 4),
            "decoder_mode": "multiscale",
            "use_self_refinement": False,
            "use_conv_stem": False,
            "use_tile_embedding": False,
            "num_tiles": 18,
            "ridge_eps": 1e-6,
        }
        notes = "Closure ablation: Ireland-wide anchor without tile embedding, warm-started from the 6-channel checkpoint."
    elif model_name == "apt_res_graphbias_adaptive_tcn_p4_ireland_u_6ch":
        training.batch_size = 16
        training.max_epochs = 500
        training.learning_rate = 1e-4
        training.scheduler_name = "warmup_cosine"
        training.warmup_epochs = 10
        training.patience = 50
        model_kwargs = {
            "patch_size": 4,
            "dim": 512,
            "depth": 6,
            "heads": 8,
            "mlp_dim": 512,
            "window_t": 2,
            "window_h": 2,
            "window_w": 2,
            "use_shifted_windows": True,
            "dropout": 0.1,
            "adaptive_graph": True,
            "adaptive_graph_dim": 32,
            "static_graph_strength": 0.5,
            "adaptive_graph_strength": 0.25,
            "temporal_dilations": (1, 2, 4),
            "use_tile_embedding": True,
            "num_tiles": 18,
            "ridge_eps": 1e-6,
        }
        notes = "Ireland-wide U-component multi-tile re-check: residual graph-bias adaptive TCN APT with time-mask input and tile embedding."
    elif model_name == "apt_multiscale_convstem_p4_ireland_u_6ch":
        training.batch_size = 16
        training.max_epochs = 500
        training.learning_rate = 1e-4
        training.scheduler_name = "warmup_cosine"
        training.warmup_epochs = 10
        training.patience = 50
        model_kwargs = {
            "patch_size": 4,
            "dim": 512,
            "depth": 6,
            "heads": 8,
            "mlp_dim": 512,
            "window_t": 2,
            "window_h": 2,
            "window_w": 2,
            "use_shifted_windows": True,
            "dropout": 0.1,
            "adaptive_graph": True,
            "adaptive_graph_dim": 32,
            "static_graph_strength": 0.5,
            "adaptive_graph_strength": 0.25,
            "temporal_dilations": (1, 2, 4),
            "decoder_mode": "multiscale",
            "use_self_refinement": False,
            "use_tail_refinement": False,
            "use_deep_supervision": False,
            "use_conv_stem": True,
            "use_tile_embedding": True,
            "num_tiles": 18,
            "ridge_eps": 1e-6,
        }
        notes = "Ireland-wide U-component multi-tile re-check: multi-scale conv-stem APT with time-mask input and tile embedding."
    elif model_name == "apt_multiscale_tilenorm_p4_ireland_u_6ch":
        training.batch_size = 16
        training.max_epochs = 120
        training.learning_rate = 3e-4
        training.scheduler_name = "warmup_cosine"
        training.warmup_epochs = 5
        training.patience = 20
        training.init_strict = False
        training.trainable_parameter_keywords = ["decoder_tile_norm"]
        model_kwargs = {
            "patch_size": 4,
            "dim": 512,
            "depth": 6,
            "heads": 8,
            "mlp_dim": 512,
            "window_t": 2,
            "window_h": 2,
            "window_w": 2,
            "use_shifted_windows": True,
            "dropout": 0.1,
            "adaptive_graph": True,
            "adaptive_graph_dim": 32,
            "static_graph_strength": 0.5,
            "adaptive_graph_strength": 0.25,
            "temporal_dilations": (1, 2, 4),
            "decoder_mode": "multiscale",
            "use_self_refinement": False,
            "use_conv_stem": False,
            "use_tile_embedding": True,
            "use_decoder_tile_norm": True,
            "num_tiles": 18,
            "ridge_eps": 1e-6,
        }
        notes = "Round-8 target-tile adaptation: freeze nationwide joint APT and train decoder-side TileNorm affine parameters only."
    elif model_name == "apt_multiscale_film_p4_ireland_u_6ch":
        training.batch_size = 16
        training.max_epochs = 120
        training.learning_rate = 2e-4
        training.scheduler_name = "warmup_cosine"
        training.warmup_epochs = 5
        training.patience = 20
        training.init_strict = False
        training.trainable_parameter_keywords = ["decoder_film"]
        model_kwargs = {
            "patch_size": 4,
            "dim": 512,
            "depth": 6,
            "heads": 8,
            "mlp_dim": 512,
            "window_t": 2,
            "window_h": 2,
            "window_w": 2,
            "use_shifted_windows": True,
            "dropout": 0.1,
            "adaptive_graph": True,
            "adaptive_graph_dim": 32,
            "static_graph_strength": 0.5,
            "adaptive_graph_strength": 0.25,
            "temporal_dilations": (1, 2, 4),
            "decoder_mode": "multiscale",
            "use_self_refinement": False,
            "use_conv_stem": False,
            "use_tile_embedding": True,
            "use_decoder_film": True,
            "adapt_tile_dim": 64,
            "num_tiles": 18,
            "ridge_eps": 1e-6,
        }
        notes = "Round-8 target-tile adaptation: freeze nationwide joint APT and train decoder-side FiLM conditioning only."
    elif model_name == "apt_multiscale_adapter_p4_ireland_u_6ch":
        training.batch_size = 16
        training.max_epochs = 120
        training.learning_rate = 1e-4
        training.scheduler_name = "warmup_cosine"
        training.warmup_epochs = 5
        training.patience = 20
        training.init_strict = False
        training.trainable_parameter_keywords = ["decoder_adapter"]
        model_kwargs = {
            "patch_size": 4,
            "dim": 512,
            "depth": 6,
            "heads": 8,
            "mlp_dim": 512,
            "window_t": 2,
            "window_h": 2,
            "window_w": 2,
            "use_shifted_windows": True,
            "dropout": 0.1,
            "adaptive_graph": True,
            "adaptive_graph_dim": 32,
            "static_graph_strength": 0.5,
            "adaptive_graph_strength": 0.25,
            "temporal_dilations": (1, 2, 4),
            "decoder_mode": "multiscale",
            "use_self_refinement": False,
            "use_conv_stem": False,
            "use_tile_embedding": True,
            "use_decoder_adapter": True,
            "adapter_bottleneck": 32,
            "num_tiles": 18,
            "ridge_eps": 1e-6,
        }
        notes = "Round-8 target-tile adaptation: freeze nationwide joint APT and train decoder-side adapters only."
    elif model_name == "apt_multiscale_hed2_p4_ireland_u_6ch":
        training.batch_size = 16
        training.max_epochs = 100
        training.learning_rate = 2e-4
        training.scheduler_name = "warmup_cosine"
        training.warmup_epochs = 5
        training.patience = 20
        training.init_strict = False
        training.init_checkpoint_path = PROJECT_ROOT / "experiments_multitile_joint" / "apt_multiscale_decoder_p4_ireland_u_6ch" / "best_model.pth"
        training.trainable_parameter_keywords = ["expert_descriptor", "expert_router", "decoder_experts"]
        model_kwargs = {
            "patch_size": 4,
            "dim": 512,
            "depth": 6,
            "heads": 8,
            "mlp_dim": 512,
            "window_t": 2,
            "window_h": 2,
            "window_w": 2,
            "use_shifted_windows": True,
            "dropout": 0.1,
            "adaptive_graph": True,
            "adaptive_graph_dim": 32,
            "static_graph_strength": 0.5,
            "adaptive_graph_strength": 0.25,
            "temporal_dilations": (1, 2, 4),
            "decoder_mode": "multiscale",
            "use_self_refinement": False,
            "use_conv_stem": False,
            "use_tile_embedding": True,
            "use_decoder_experts": True,
            "num_decoder_experts": 2,
            "expert_condition_dim": 128,
            "expert_router_hidden_dim": 64,
            "expert_temperature": 1.0,
            "expert_balance_weight": 0.05,
            "expert_entropy_weight": 0.01,
            "num_tiles": 18,
            "ridge_eps": 1e-6,
        }
        notes = "Round-10 single-seed screen: shared nationwide APT with heterogeneity-aware 2-expert decoder and soft routing."
    elif model_name == "apt_multiscale_hed2v2_p4_ireland_u_6ch":
        training.batch_size = 16
        training.max_epochs = 100
        training.learning_rate = 2e-4
        training.scheduler_name = "warmup_cosine"
        training.warmup_epochs = 5
        training.patience = 20
        training.init_strict = False
        training.init_checkpoint_path = PROJECT_ROOT / "experiments_multitile_joint" / "apt_multiscale_decoder_p4_ireland_u_6ch" / "best_model.pth"
        training.trainable_parameter_keywords = [
            "expert_descriptor",
            "expert_router",
            "decoder_experts",
            "multiscale_decoder.fuse2",
            "multiscale_decoder.out_head",
        ]
        model_kwargs = {
            "patch_size": 4,
            "dim": 512,
            "depth": 6,
            "heads": 8,
            "mlp_dim": 512,
            "window_t": 2,
            "window_h": 2,
            "window_w": 2,
            "use_shifted_windows": True,
            "dropout": 0.1,
            "adaptive_graph": True,
            "adaptive_graph_dim": 32,
            "static_graph_strength": 0.5,
            "adaptive_graph_strength": 0.25,
            "temporal_dilations": (1, 2, 4),
            "decoder_mode": "multiscale",
            "use_self_refinement": False,
            "use_conv_stem": False,
            "use_tile_embedding": True,
            "use_decoder_experts": True,
            "expert_version": "v2",
            "num_decoder_experts": 2,
            "expert_condition_dim": 128,
            "expert_router_hidden_dim": 96,
            "expert_temperature": 1.0,
            "expert_router_dropout": 0.1,
            "expert_hidden_mult": 1.0,
            "expert_balance_weight": 0.05,
            "expert_entropy_weight": 0.002,
            "tile_coord_table": _load_ireland_tile_coord_table(),
            "num_tiles": 18,
            "ridge_eps": 1e-6,
        }
        notes = "Round-10 A.2 base: richer heterogeneity descriptor, late decoder partial unfreeze, and stronger 2-expert decoder tails."
    elif model_name == "apt_multiscale_hed2v2wide_p4_ireland_u_6ch":
        training.batch_size = 16
        training.max_epochs = 100
        training.learning_rate = 2e-4
        training.scheduler_name = "warmup_cosine"
        training.warmup_epochs = 5
        training.patience = 20
        training.init_strict = False
        training.init_checkpoint_path = PROJECT_ROOT / "experiments_multitile_joint" / "apt_multiscale_decoder_p4_ireland_u_6ch" / "best_model.pth"
        training.trainable_parameter_keywords = [
            "expert_descriptor",
            "expert_router",
            "decoder_experts",
            "multiscale_decoder.fuse2",
            "multiscale_decoder.out_head",
        ]
        model_kwargs = {
            "patch_size": 4,
            "dim": 512,
            "depth": 6,
            "heads": 8,
            "mlp_dim": 512,
            "window_t": 2,
            "window_h": 2,
            "window_w": 2,
            "use_shifted_windows": True,
            "dropout": 0.1,
            "adaptive_graph": True,
            "adaptive_graph_dim": 32,
            "static_graph_strength": 0.5,
            "adaptive_graph_strength": 0.25,
            "temporal_dilations": (1, 2, 4),
            "decoder_mode": "multiscale",
            "use_self_refinement": False,
            "use_conv_stem": False,
            "use_tile_embedding": True,
            "use_decoder_experts": True,
            "expert_version": "v2",
            "num_decoder_experts": 2,
            "expert_condition_dim": 128,
            "expert_router_hidden_dim": 96,
            "expert_temperature": 1.0,
            "expert_router_dropout": 0.1,
            "expert_hidden_mult": 1.25,
            "expert_balance_weight": 0.05,
            "expert_entropy_weight": 0.002,
            "tile_coord_table": _load_ireland_tile_coord_table(),
            "num_tiles": 18,
            "ridge_eps": 1e-6,
        }
        notes = "Round-10 A.2 wide: richer heterogeneity descriptor, late decoder partial unfreeze, and slightly wider 2-expert decoder tails."
    elif model_name == "apt_multiscale_decoder_p4_ireland_ue7_u":
        training.batch_size = 16
        training.max_epochs = 300
        training.learning_rate = 5e-5
        training.scheduler_name = "warmup_cosine"
        training.warmup_epochs = 5
        training.patience = 40
        training.init_strict = False
        training.init_checkpoint_path = PROJECT_ROOT / "experiments_multitile_joint" / "apt_multiscale_decoder_p4_ireland_u_6ch" / "best_model.pth"
        model_kwargs = {
            "patch_size": 4,
            "dim": 512,
            "depth": 6,
            "heads": 8,
            "mlp_dim": 512,
            "window_t": 2,
            "window_h": 2,
            "window_w": 2,
            "use_shifted_windows": True,
            "dropout": 0.1,
            "adaptive_graph": True,
            "adaptive_graph_dim": 32,
            "static_graph_strength": 0.5,
            "adaptive_graph_strength": 0.25,
            "temporal_dilations": (1, 2, 4),
            "decoder_mode": "multiscale",
            "use_self_refinement": False,
            "use_conv_stem": False,
            "use_tile_embedding": True,
            "num_tiles": 18,
            "ridge_eps": 1e-6,
        }
        notes = "Round-11 A.1 control: shared U+E input with U-only forecasting head, warm-started from the nationwide U-only anchor."
    elif model_name == "apt_multiscale_decoder_p4_ireland_ue7_multitask":
        training.batch_size = 16
        training.max_epochs = 300
        training.learning_rate = 5e-5
        training.scheduler_name = "warmup_cosine"
        training.warmup_epochs = 5
        training.patience = 40
        training.init_strict = False
        training.init_checkpoint_path = PROJECT_ROOT / "experiments_multitile_joint" / "apt_multiscale_decoder_p4_ireland_u_6ch" / "best_model.pth"
        model_kwargs = {
            "patch_size": 4,
            "dim": 512,
            "depth": 6,
            "heads": 8,
            "mlp_dim": 512,
            "window_t": 2,
            "window_h": 2,
            "window_w": 2,
            "use_shifted_windows": True,
            "dropout": 0.1,
            "adaptive_graph": True,
            "adaptive_graph_dim": 32,
            "static_graph_strength": 0.5,
            "adaptive_graph_strength": 0.25,
            "temporal_dilations": (1, 2, 4),
            "decoder_mode": "multiscale",
            "use_self_refinement": False,
            "use_conv_stem": False,
            "use_tile_embedding": True,
            "use_auxiliary_forecast_head": True,
            "auxiliary_loss_weight": 0.2,
            "num_tiles": 18,
            "ridge_eps": 1e-6,
        }
        notes = "Round-11 A.1 multitask: shared U+E input with U main forecasting head and auxiliary E head."
    elif model_name == "apt_multiscale_decoder_p4_ireland_ue9_u":
        training.batch_size = 16
        training.max_epochs = 300
        training.learning_rate = 5e-5
        training.scheduler_name = "warmup_cosine"
        training.warmup_epochs = 5
        training.patience = 40
        training.init_strict = False
        training.init_checkpoint_path = PROJECT_ROOT / "experiments_multitile_joint" / "apt_multiscale_decoder_p4_ireland_u_6ch" / "best_model.pth"
        model_kwargs = {
            "patch_size": 4,
            "dim": 512,
            "depth": 6,
            "heads": 8,
            "mlp_dim": 512,
            "window_t": 2,
            "window_h": 2,
            "window_w": 2,
            "use_shifted_windows": True,
            "dropout": 0.1,
            "adaptive_graph": True,
            "adaptive_graph_dim": 32,
            "static_graph_strength": 0.5,
            "adaptive_graph_strength": 0.25,
            "temporal_dilations": (1, 2, 4),
            "decoder_mode": "multiscale",
            "use_self_refinement": False,
            "use_conv_stem": False,
            "use_tile_embedding": True,
            "num_tiles": 18,
            "ridge_eps": 1e-6,
        }
        notes = "Round-11.5 control: shared U+E 9-channel input with U-only forecasting head, including E velocity and acceleration descriptors."
    elif model_name == "apt_multiscale_decoder_p4_ireland_ue9_multitask":
        training.batch_size = 16
        training.max_epochs = 300
        training.learning_rate = 5e-5
        training.scheduler_name = "warmup_cosine"
        training.warmup_epochs = 5
        training.patience = 40
        training.init_strict = False
        training.init_checkpoint_path = PROJECT_ROOT / "experiments_multitile_joint" / "apt_multiscale_decoder_p4_ireland_u_6ch" / "best_model.pth"
        model_kwargs = {
            "patch_size": 4,
            "dim": 512,
            "depth": 6,
            "heads": 8,
            "mlp_dim": 512,
            "window_t": 2,
            "window_h": 2,
            "window_w": 2,
            "use_shifted_windows": True,
            "dropout": 0.1,
            "adaptive_graph": True,
            "adaptive_graph_dim": 32,
            "static_graph_strength": 0.5,
            "adaptive_graph_strength": 0.25,
            "temporal_dilations": (1, 2, 4),
            "decoder_mode": "multiscale",
            "use_self_refinement": False,
            "use_conv_stem": False,
            "use_tile_embedding": True,
            "use_auxiliary_forecast_head": True,
            "auxiliary_loss_weight": 0.2,
            "num_tiles": 18,
            "ridge_eps": 1e-6,
        }
        notes = "Round-11.5 multitask: shared U+E 9-channel input with U main forecasting head and auxiliary E head."
    elif model_name == "apt_convstem_p4_5ch":
        training.batch_size = 4
        training.max_epochs = 500
        model_kwargs = {
            "patch_size": 4,
            "dim": 512,
            "depth": 6,
            "heads": 8,
            "mlp_dim": 512,
            "window_t": 2,
            "window_h": 2,
            "window_w": 2,
            "use_shifted_windows": True,
            "dropout": 0.1,
            "adaptive_graph": True,
            "adaptive_graph_dim": 32,
            "static_graph_strength": 0.5,
            "adaptive_graph_strength": 0.25,
            "temporal_dilations": (1, 2, 4),
            "decoder_mode": "plain",
            "use_self_refinement": False,
            "use_conv_stem": True,
            "ridge_eps": 1e-6,
        }
        notes = "Round-5 single-seed screen: replace the patchify stem with a lightweight conv stem."
    elif model_name == "apt_multiscale_convstem_p4_5ch":
        training.batch_size = 4
        training.max_epochs = 500
        model_kwargs = {
            "patch_size": 4,
            "dim": 512,
            "depth": 6,
            "heads": 8,
            "mlp_dim": 512,
            "window_t": 2,
            "window_h": 2,
            "window_w": 2,
            "use_shifted_windows": True,
            "dropout": 0.1,
            "adaptive_graph": True,
            "adaptive_graph_dim": 32,
            "static_graph_strength": 0.5,
            "adaptive_graph_strength": 0.25,
            "temporal_dilations": (1, 2, 4),
            "decoder_mode": "multiscale",
            "use_self_refinement": False,
            "use_tail_refinement": False,
            "use_deep_supervision": False,
            "use_conv_stem": True,
            "ridge_eps": 1e-6,
        }
        notes = "Round-6 single-seed screen: combine the current best multi-scale decoder with a lightweight conv stem."
    elif model_name == "apt_simple_feature_pyramid_p4_5ch":
        training.batch_size = 4
        training.max_epochs = 500
        model_kwargs = {
            "patch_size": 4,
            "dim": 512,
            "depth": 6,
            "heads": 8,
            "mlp_dim": 512,
            "window_t": 2,
            "window_h": 2,
            "window_w": 2,
            "use_shifted_windows": True,
            "dropout": 0.1,
            "adaptive_graph": True,
            "adaptive_graph_dim": 32,
            "static_graph_strength": 0.5,
            "adaptive_graph_strength": 0.25,
            "temporal_dilations": (1, 2, 4),
            "decoder_mode": "simple_pyramid",
            "use_self_refinement": False,
            "use_tail_refinement": False,
            "use_deep_supervision": False,
            "use_conv_stem": False,
            "ridge_eps": 1e-6,
        }
        notes = "Round-6 single-seed screen: replace skip-heavy dense decoding with a simple feature pyramid decoder."
    elif model_name == "apt_multiscale_tail_refine_p4_5ch":
        training.batch_size = 4
        training.max_epochs = 500
        model_kwargs = {
            "patch_size": 4,
            "dim": 512,
            "depth": 6,
            "heads": 8,
            "mlp_dim": 512,
            "window_t": 2,
            "window_h": 2,
            "window_w": 2,
            "use_shifted_windows": True,
            "dropout": 0.1,
            "adaptive_graph": True,
            "adaptive_graph_dim": 32,
            "static_graph_strength": 0.5,
            "adaptive_graph_strength": 0.25,
            "temporal_dilations": (1, 2, 4),
            "decoder_mode": "multiscale",
            "use_self_refinement": False,
            "use_tail_refinement": True,
            "use_deep_supervision": False,
            "use_conv_stem": False,
            "refinement_tail_weight": 0.5,
            "stage1_loss_weight": 0.25,
            "tail_refine_hidden_dim": 32,
            "ridge_eps": 1e-6,
        }
        notes = "Round-6 single-seed screen: preserve the best multi-scale decoder and only refine the long-horizon tail."
    elif model_name == "apt_multiscale_deepsup_p4_5ch":
        training.batch_size = 4
        training.max_epochs = 500
        model_kwargs = {
            "patch_size": 4,
            "dim": 512,
            "depth": 6,
            "heads": 8,
            "mlp_dim": 512,
            "window_t": 2,
            "window_h": 2,
            "window_w": 2,
            "use_shifted_windows": True,
            "dropout": 0.1,
            "adaptive_graph": True,
            "adaptive_graph_dim": 32,
            "static_graph_strength": 0.5,
            "adaptive_graph_strength": 0.25,
            "temporal_dilations": (1, 2, 4),
            "decoder_mode": "multiscale",
            "use_self_refinement": False,
            "use_tail_refinement": False,
            "use_deep_supervision": True,
            "use_conv_stem": False,
            "aux_mid_loss_weight": 0.3,
            "aux_coarse_loss_weight": 0.1,
            "ridge_eps": 1e-6,
        }
        notes = "Round-6 single-seed screen: add deep supervision to the current best multi-scale dense decoder."
    elif model_name == "apt_msd_ssm_p4_5ch":
        training.batch_size = 16
        training.max_epochs = 500
        training.learning_rate = 5e-5
        training.scheduler_name = "warmup_cosine"
        training.warmup_epochs = 5
        model_kwargs = {
            "patch_size": 4,
            "dim": 512,
            "depth": 6,
            "heads": 8,
            "mlp_dim": 512,
            "window_t": 2,
            "window_h": 2,
            "window_w": 2,
            "use_shifted_windows": True,
            "dropout": 0.1,
            "adaptive_graph": True,
            "adaptive_graph_dim": 32,
            "static_graph_strength": 0.5,
            "adaptive_graph_strength": 0.25,
            "temporal_dilations": (1, 2, 4),
            "temporal_branch_mode": "ssm",
            "ssm_state_dim": 32,
            "ssm_expand": 2,
            "decoder_mode": "multiscale",
            "use_tail_refinement": False,
            "refinement_tail_weight": 0.5,
            "stage1_loss_weight": 0.25,
            "tail_refine_hidden_dim": 32,
            "use_differential_loss": False,
            "diff_lambda_d1": 0.2,
            "diff_lambda_d2": 0.1,
            "ridge_eps": 1e-6,
        }
        notes = "Round-7 staged screen: keep the multi-scale dense decoder and replace the temporal TCN branch with an SSM branch."
    elif model_name not in {"persistence", "linear_extrapolation", "seasonal_naive"}:
        raise KeyError(f"Unknown model name: {model_name}")

    config = ExperimentConfig(
        model_name=model_name,
        dataset=DatasetConfig(),
        training=training,
        model_kwargs=model_kwargs,
        notes=notes,
    )
    if model_name == "apt_res_local_shifted_p4_6ch":
        config.dataset.variant = "ablation_seasonality_6ch"
        config.input_label = "6ch causal input"
    elif model_name == "apt_multiscale_decoder_p4_ireland_u_6ch":
        config.dataset.root = PROJECT_ROOT / "data" / "processed" / "ireland_multitile_u_joint_e32n34"
        config.dataset.variant = "joint_6ch_time_mask"
        config.input_label = "6ch causal input"
    elif model_name == "apt_multiscale_decoder_p4_ireland_u_5ch_notimemask":
        config.dataset.root = PROJECT_ROOT / "data" / "processed" / "ireland_multitile_u_joint_e32n34"
        config.dataset.variant = "joint_5ch_no_time_mask"
        config.input_label = "5ch causal input (no time_mask)"
    elif model_name == "apt_multiscale_decoder_p4_ireland_u_6ch_notileemb":
        config.dataset.root = PROJECT_ROOT / "data" / "processed" / "ireland_multitile_u_joint_e32n34"
        config.dataset.variant = "joint_6ch_time_mask"
        config.input_label = "6ch causal input (no tile embedding)"
    elif model_name == "apt_res_graphbias_adaptive_tcn_p4_ireland_u_6ch":
        config.dataset.root = PROJECT_ROOT / "data" / "processed" / "ireland_multitile_u_joint_e32n34"
        config.dataset.variant = "joint_6ch_time_mask"
        config.input_label = "6ch causal input"
    elif model_name == "apt_multiscale_convstem_p4_ireland_u_6ch":
        config.dataset.root = PROJECT_ROOT / "data" / "processed" / "ireland_multitile_u_joint_e32n34"
        config.dataset.variant = "joint_6ch_time_mask"
        config.input_label = "6ch causal input"
    elif model_name in {
        "apt_multiscale_tilenorm_p4_ireland_u_6ch",
        "apt_multiscale_film_p4_ireland_u_6ch",
        "apt_multiscale_adapter_p4_ireland_u_6ch",
        "apt_multiscale_hed2_p4_ireland_u_6ch",
        "apt_multiscale_hed2v2_p4_ireland_u_6ch",
        "apt_multiscale_hed2v2wide_p4_ireland_u_6ch",
        "apt_multiscale_decoder_p4_ireland_ue7_u",
        "apt_multiscale_decoder_p4_ireland_ue7_multitask",
        "apt_multiscale_decoder_p4_ireland_ue9_u",
        "apt_multiscale_decoder_p4_ireland_ue9_multitask",
    }:
        config.dataset.root = PROJECT_ROOT / "data" / "processed" / ("ireland_multitile_ue_joint_e32n34" if model_name in {
            "apt_multiscale_decoder_p4_ireland_ue7_u",
            "apt_multiscale_decoder_p4_ireland_ue7_multitask",
        } else ("ireland_multitile_ue9_joint_e32n34" if model_name in {
            "apt_multiscale_decoder_p4_ireland_ue9_u",
            "apt_multiscale_decoder_p4_ireland_ue9_multitask",
        } else "ireland_multitile_u_joint_e32n34"))
        config.dataset.variant = "joint_6ch_time_mask" if model_name in {
            "apt_multiscale_hed2_p4_ireland_u_6ch",
            "apt_multiscale_hed2v2_p4_ireland_u_6ch",
            "apt_multiscale_hed2v2wide_p4_ireland_u_6ch",
        } else ("joint_7ch_ue" if model_name in {
            "apt_multiscale_decoder_p4_ireland_ue7_u",
            "apt_multiscale_decoder_p4_ireland_ue7_multitask",
        } else ("joint_9ch_ue" if model_name in {
            "apt_multiscale_decoder_p4_ireland_ue9_u",
            "apt_multiscale_decoder_p4_ireland_ue9_multitask",
        } else "target_6ch_time_mask"))
        config.input_label = "7ch U+E causal input" if model_name in {
            "apt_multiscale_decoder_p4_ireland_ue7_u",
            "apt_multiscale_decoder_p4_ireland_ue7_multitask",
        } else ("9ch U+E causal input" if model_name in {
            "apt_multiscale_decoder_p4_ireland_ue9_u",
            "apt_multiscale_decoder_p4_ireland_ue9_multitask",
        } else "6ch causal input")
    return config


def create_deep_model(
    model_name: str,
    input_channels: int,
    image_size: tuple[int, int],
    input_len: int,
    output_len: int,
    model_kwargs: dict[str, object] | None = None,
):
    kwargs = dict(model_kwargs or {})

    if model_name == "cnn_lstm_5ch":
        return CNNLSTMForecaster(input_channels=input_channels, image_size=image_size, output_len=output_len, **kwargs)
    if model_name == "convlstm_5ch":
        return ConvLSTMForecaster(input_channels=input_channels, output_len=output_len, **kwargs)
    if model_name == "ac_stgcn_5ch":
        return ACSTGCN(input_channels=input_channels, image_size=image_size, input_len=input_len, output_len=output_len, **kwargs)
    if model_name == "ac_staeformer_5ch":
        return ACSTAEformer(input_channels=input_channels, image_size=image_size, input_len=input_len, output_len=output_len, **kwargs)
    if model_name == "apt_5ch_main":
        return APTTransformer(input_channels=input_channels, image_size=image_size, input_len=input_len, output_len=output_len, **kwargs)
    if model_name == "apt_res_5ch":
        ridge_eps = float(kwargs.pop("ridge_eps", 1e-6))
        backbone = APTTransformer(input_channels=input_channels, image_size=image_size, input_len=input_len, output_len=output_len, **kwargs)
        return APTResidualForecaster(backbone=backbone, ridge_eps=ridge_eps)
    if model_name == "apt_local_5ch":
        return APTLocalTransformer(input_channels=input_channels, image_size=image_size, input_len=input_len, output_len=output_len, **kwargs)
    if model_name == "apt_res_local_5ch":
        ridge_eps = float(kwargs.pop("ridge_eps", 1e-6))
        backbone = APTLocalTransformer(input_channels=input_channels, image_size=image_size, input_len=input_len, output_len=output_len, **kwargs)
        return APTResidualForecaster(backbone=backbone, ridge_eps=ridge_eps)
    if model_name in {"apt_res_local_shifted_p8_5ch", "apt_res_local_shifted_p4_5ch", "apt_res_local_shifted_p16_5ch"}:
        ridge_eps = float(kwargs.pop("ridge_eps", 1e-6))
        backbone = APTLocalTransformer(input_channels=input_channels, image_size=image_size, input_len=input_len, output_len=output_len, **kwargs)
        return APTResidualForecaster(backbone=backbone, ridge_eps=ridge_eps)
    if model_name == "apt_res_local_hierpatch_5ch":
        ridge_eps = float(kwargs.pop("ridge_eps", 1e-6))
        backbone = APTHierarchicalLocalTransformer(
            input_channels=input_channels,
            image_size=image_size,
            input_len=input_len,
            output_len=output_len,
            **kwargs,
        )
        return APTResidualForecaster(backbone=backbone, ridge_eps=ridge_eps)
    if model_name == "apt_local_shifted_p4_5ch":
        return APTLocalTransformer(input_channels=input_channels, image_size=image_size, input_len=input_len, output_len=output_len, **kwargs)
    if model_name in {"apt_res_local_p4_5ch", "apt_res_local_shifted_p4_6ch"}:
        ridge_eps = float(kwargs.pop("ridge_eps", 1e-6))
        backbone = APTLocalTransformer(input_channels=input_channels, image_size=image_size, input_len=input_len, output_len=output_len, **kwargs)
        return APTResidualForecaster(backbone=backbone, ridge_eps=ridge_eps)
    if model_name in {"apt_res_graphbias_static_p4_5ch", "apt_res_graphbias_adaptive_p4_5ch"}:
        ridge_eps = float(kwargs.pop("ridge_eps", 1e-6))
        backbone = APTGraphBiasLocalTransformer(
            input_channels=input_channels,
            image_size=image_size,
            input_len=input_len,
            output_len=output_len,
            **kwargs,
        )
        return APTResidualForecaster(backbone=backbone, ridge_eps=ridge_eps)
    if model_name in {"apt_res_graphbias_adaptive_tcn_p4_5ch", "apt_res_graphbias_adaptive_tcn_p4_ireland_u_6ch"}:
        ridge_eps = float(kwargs.pop("ridge_eps", 1e-6))
        backbone = APTGraphBiasTCNLocalTransformer(
            input_channels=input_channels,
            image_size=image_size,
            input_len=input_len,
            output_len=output_len,
            **kwargs,
        )
        return APTResidualForecaster(backbone=backbone, ridge_eps=ridge_eps)
    if model_name == "apt_res_graphbias_adaptive_revin_p4_5ch":
        ridge_eps = float(kwargs.pop("ridge_eps", 1e-6))
        use_revin = bool(kwargs.pop("use_revin", False))
        revin_eps = float(kwargs.pop("revin_eps", 1e-5))
        backbone = APTGraphBiasLocalTransformer(
            input_channels=input_channels,
            image_size=image_size,
            input_len=input_len,
            output_len=output_len,
            **kwargs,
        )
        return APTResidualForecaster(backbone=backbone, ridge_eps=ridge_eps, use_revin=use_revin, revin_eps=revin_eps)
    if model_name in {"apt_res_graphmp_p4_5ch", "apt_res_graphmp_structenc_p4_5ch", "apt_res_diffgraphtcn_p4_5ch"}:
        ridge_eps = float(kwargs.pop("ridge_eps", 1e-6))
        backbone = APTGraphMPHybridLocalTransformer(
            input_channels=input_channels,
            image_size=image_size,
            input_len=input_len,
            output_len=output_len,
            **kwargs,
        )
        return APTResidualForecaster(backbone=backbone, ridge_eps=ridge_eps)
    if model_name in {
        "apt_horizon_query_p4_5ch",
        "apt_horizon_query_refine_p4_5ch",
        "apt_multiscale_decoder_p4_5ch",
        "apt_multiscale_decoder_p4_ireland_u_6ch",
        "apt_multiscale_decoder_p4_ireland_u_5ch_notimemask",
        "apt_multiscale_decoder_p4_ireland_u_6ch_notileemb",
        "apt_multiscale_convstem_p4_ireland_u_6ch",
        "apt_multiscale_tilenorm_p4_ireland_u_6ch",
        "apt_multiscale_film_p4_ireland_u_6ch",
        "apt_multiscale_adapter_p4_ireland_u_6ch",
        "apt_multiscale_hed2_p4_ireland_u_6ch",
        "apt_multiscale_hed2v2_p4_ireland_u_6ch",
        "apt_multiscale_hed2v2wide_p4_ireland_u_6ch",
        "apt_multiscale_decoder_p4_ireland_ue7_u",
        "apt_multiscale_decoder_p4_ireland_ue7_multitask",
        "apt_multiscale_decoder_p4_ireland_ue9_u",
        "apt_multiscale_decoder_p4_ireland_ue9_multitask",
        "apt_convstem_p4_5ch",
        "apt_multiscale_convstem_p4_5ch",
        "apt_simple_feature_pyramid_p4_5ch",
        "apt_multiscale_tail_refine_p4_5ch",
        "apt_multiscale_deepsup_p4_5ch",
        "apt_msd_ssm_p4_5ch",
    }:
        ridge_eps = float(kwargs.pop("ridge_eps", 1e-6))
        backbone_cls = APTRound5ForecastTransformer if model_name != "apt_msd_ssm_p4_5ch" else APTRound7ForecastTransformer
        backbone = backbone_cls(
            input_channels=input_channels,
            image_size=image_size,
            input_len=input_len,
            output_len=output_len,
            **kwargs,
        )
        return APTResidualForecaster(backbone=backbone, ridge_eps=ridge_eps)
    raise KeyError(f"Unknown deep model: {model_name}")


def display_name_for(model_name: str) -> str:
    return MODEL_DISPLAY_NAMES[model_name]


__all__ = [
    "build_default_experiment_config",
    "create_deep_model",
    "create_rule_baseline",
    "display_name_for",
]
