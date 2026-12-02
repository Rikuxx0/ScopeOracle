"""Exact Stage-A architecture and training hyperparameters."""

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class RMBConfig:
    input_dim: int = 2560
    z_dim: int = 256
    k_mech: int = 32
    subspace_rank: int = 8
    dropout: float = 0.1
    eps: float = 1e-8
    lambda_recon: float = 1.0
    lambda_sparse: float = 0.01
    lambda_diverse: float = 0.01
    lambda_coverage: float = 0.01

    def __post_init__(self) -> None:
        if min(self.input_dim, self.z_dim, self.k_mech, self.subspace_rank) < 1:
            raise ValueError("RMB dimensions must be positive")
        if (
            self.subspace_rank > self.z_dim
            or not 0 <= self.dropout < 1
            or self.eps <= 0
        ):
            raise ValueError("Invalid RMB rank, dropout, or epsilon")
        if (
            min(
                self.lambda_recon,
                self.lambda_sparse,
                self.lambda_diverse,
                self.lambda_coverage,
            )
            < 0
        ):
            raise ValueError("Loss weights must be nonnegative")


@dataclass(frozen=True)
class RMBTrainingConfig:
    batch_size: int = 32
    epochs: int = 30
    learning_rate: float = 5e-4
    weight_decay: float = 1e-4
    seed: int = 42
    device: str = "auto"
    grad_clip_norm: float = 1.0

    def __post_init__(self) -> None:
        if self.batch_size < 1 or self.epochs < 1 or self.seed < 0:
            raise ValueError("Invalid batch size, epochs, or seed")
        if self.learning_rate <= 0 or self.weight_decay < 0 or self.grad_clip_norm <= 0:
            raise ValueError("Invalid optimizer settings")
        if self.device not in {"auto", "cpu", "mps"}:
            raise ValueError("Device must be auto, cpu, or mps")


def load_config(path: str | Path) -> tuple[RMBConfig, RMBTrainingConfig]:
    document = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(document, dict) or set(document) != {"model", "training"}:
        raise ValueError("RMB config must contain model and training mappings")
    return RMBConfig(**document["model"]), RMBTrainingConfig(**document["training"])
