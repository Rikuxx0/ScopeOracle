"""Explicit Stage-B architecture and Scope training settings."""

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class StageBConfig:
    raw_dim: int = 256
    hidden_size: int = 256
    gru_layers: int = 1
    dropout: float = 0.1
    mil_topk: int = 3
    horizons: tuple[int, ...] = (1, 3, 5)

    def __post_init__(self) -> None:
        if min(self.raw_dim, self.hidden_size, self.gru_layers, self.mil_topk) < 1:
            raise ValueError("Stage-B dimensions must be positive")
        if not 0 <= self.dropout < 1:
            raise ValueError("Invalid dropout")
        if not self.horizons or tuple(sorted(set(self.horizons))) != self.horizons:
            raise ValueError("Horizons must be unique, sorted, and nonempty")
        if any(h < 1 for h in self.horizons):
            raise ValueError("Horizons must be positive")


@dataclass(frozen=True)
class StageBTrainingConfig:
    batch_size: int = 32
    epochs: int = 30
    learning_rate: float = 5e-4
    weight_decay: float = 1e-4
    seed: int = 42
    device: str = "auto"
    grad_clip_norm: float = 1.0
    use_pos_weight: bool = False

    def __post_init__(self) -> None:
        if self.batch_size < 1 or self.epochs < 1 or self.seed < 0:
            raise ValueError("Invalid batch size, epochs, or seed")
        if self.learning_rate <= 0 or self.weight_decay < 0 or self.grad_clip_norm <= 0:
            raise ValueError("Invalid optimizer settings")
        if self.device not in {"auto", "cpu", "mps"}:
            raise ValueError("Device must be auto, cpu, or mps")


def load_config(path: str | Path) -> tuple[StageBConfig, StageBTrainingConfig]:
    document = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(document, dict) or set(document) != {"model", "training"}:
        raise ValueError("Stage-B config requires model and training mappings")
    model = dict(document["model"])
    model["horizons"] = tuple(model["horizons"])
    return StageBConfig(**model), StageBTrainingConfig(**document["training"])
