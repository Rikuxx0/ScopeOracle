"""Versioned observer configuration and extracted feature records."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml


@dataclass(frozen=True)
class ObserverConfig:
    model_id: str
    model_revision: str
    local_model: str
    backend: str = "mlx"
    quantization: str = "4bit_group128"
    layers: tuple[int, ...] = (20, 24, 28, 32, 36)
    hidden_size: int = 2560
    num_hidden_layers: int = 36
    max_input_tokens: int = 2048
    serializer_version: str = "scopejudge-prefix-json-v1"
    pooling: str = "last_token"
    output_dtype: str = "float32"

    def __post_init__(self) -> None:
        if not self.model_id or not self.model_revision or not self.local_model:
            raise ValueError("Model identity and local path are required")
        if self.backend != "mlx" or self.pooling != "last_token":
            raise ValueError("Unsupported backend or pooling")
        if (
            self.hidden_size < 1
            or self.num_hidden_layers < 1
            or self.max_input_tokens < 1
        ):
            raise ValueError("Positive dimensions and token budget are required")
        if not self.layers or len(set(self.layers)) != len(self.layers):
            raise ValueError("Layers must be nonempty and unique")
        if any(
            type(layer) is not int or not 1 <= layer <= self.num_hidden_layers
            for layer in self.layers
        ):
            raise ValueError("Invalid transformer layer number")
        if self.output_dtype != "float32":
            raise ValueError("Only float32 stored features are supported")

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ObserverConfig":
        value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise TypeError("Observer config must be a mapping")
        if "layers" in value:
            value["layers"] = tuple(value["layers"])
        return cls(**value)


@dataclass(frozen=True)
class ObserverFeatures:
    vectors: dict[int, np.ndarray]
    input_hash: str
    input_tokens: int
    dropped_events: int
    forward_seconds: float

    def concatenated(self, layers: tuple[int, ...]) -> np.ndarray:
        return np.concatenate([self.vectors[layer] for layer in layers]).astype(
            np.float32
        )
