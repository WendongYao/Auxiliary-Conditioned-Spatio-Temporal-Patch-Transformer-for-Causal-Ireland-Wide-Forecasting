from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch

from .constants import DEFAULT_DATASET_ROOT, DEFAULT_EXPERIMENTS_ROOT, DEFAULT_INPUT_LABEL, PROJECT_SEED


def _serialize_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: _serialize_value(inner) for key, inner in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serialize_value(inner) for inner in value]
    return value


@dataclass
class DatasetConfig:
    root: Path = DEFAULT_DATASET_ROOT
    variant: str = "main_5ch"
    load_raw_disp_maps: bool = False

    def resolved_root(self) -> Path:
        return Path(self.root).resolve()


@dataclass
class TrainingConfig:
    seed: int = PROJECT_SEED
    batch_size: int = 4
    grad_accum_steps: int = 1
    max_epochs: int = 200
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    patience: int = 30
    scheduler_name: str = "plateau"
    scheduler_patience: int = 10
    scheduler_factor: float = 0.5
    warmup_epochs: int = 0
    scheduler_min_lr: float = 1e-6
    init_checkpoint_path: Path | None = None
    resume_checkpoint_path: Path | None = None
    init_strict: bool = True
    save_latest_checkpoint: bool = True
    trainable_parameter_keywords: list[str] = field(default_factory=list)
    num_workers: int = 0
    deterministic: bool = True
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class ExperimentConfig:
    model_name: str
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    model_kwargs: dict[str, Any] = field(default_factory=dict)
    experiments_root: Path = DEFAULT_EXPERIMENTS_ROOT
    output_dir_name: str | None = None
    input_label: str = DEFAULT_INPUT_LABEL
    notes: str = ""
    save_predictions: bool = True

    @property
    def experiment_dir(self) -> Path:
        from .constants import MODEL_OUTPUT_DIRS

        output_dir_name = self.output_dir_name or MODEL_OUTPUT_DIRS[self.model_name]
        return Path(self.experiments_root).resolve() / output_dir_name

    def to_json_dict(self) -> dict[str, Any]:
        return _serialize_value(asdict(self))
