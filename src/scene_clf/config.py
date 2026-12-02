"""Configuration objects for Member 1 (Data pipeline + Baseline CNNs).

Everything that defines an experiment (data layout, split strategy,
model choice, training hyper-parameters) lives in these dataclasses.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional


@dataclass
class DataConfig:
    """Where the data lives and how it is fed to the model."""

    root: str = "Data"                # dir containing data/, test/, labels.csv, test.csv
    train_dir: str = "data"           # subdir of root with training images
    test_dir: str = "test"            # subdir of root with test images
    labels_csv: str = "labels.csv"
    test_csv: str = "test.csv"
    split_csv: Optional[str] = None   # optional pre-computed split.csv (image_id,label,split)
    image_size: int = 224             # model input resolution
    val_fraction: float = 0.20        # stratified hold-out fraction (when split_csv is None)
    batch_size: int = 64
    num_workers: int = 2
    seed: int = 42
    augment: bool = True              # train-time augmentation on/off
    heavy_augment: bool = False       # stronger augmentation pipeline


@dataclass
class ModelConfig:
    """Which baseline architecture to build and its knobs."""

    name: str = "vgg_style"           # simple_cnn | vgg_style
    num_classes: int = 11
    dropout: float = 0.3
    base_channels: int = 32
    pretrained: bool = False
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TrainConfig:
    """Optimisation settings."""

    epochs: int = 40
    lr: float = 1e-3
    weight_decay: float = 1e-4
    optimizer: str = "adamw"          # adamw | sgd
    momentum: float = 0.9             # sgd only
    scheduler: str = "cosine"         # cosine | cosine_warmup | plateau | none
    warmup_epochs: int = 3
    early_stopping_patience: int = 7
    class_weighted: bool = False
    label_smoothing: float = 0.0
    grad_clip: float = 1.0
    mixup_alpha: float = 0.0
    cutmix_alpha: float = 0.0
    swa: bool = False
    swa_lr: float = 1e-4
    swa_start_epoch: int = 15
    freeze_backbone_epochs: int = 0
    device: str = "auto"              # auto | cpu | cuda
    out_dir: str = "runs/vgg_style"
    seed: int = 42


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def from_json(cls, path: str | Path) -> "Config":
        raw = json.loads(Path(path).read_text())
        return cls(
            data=DataConfig(**raw.get("data", {})),
            model=ModelConfig(**raw.get("model", {})),
            train=TrainConfig(**raw.get("train", {})),
        )
