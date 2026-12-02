from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class LLMConfig:
    model_id: str
    revision: str
    backend: str = "mlx"
    device: str = "metal"
    dtype: str = "quantized_4bit"
    seed: int = 42
    max_input_tokens: int = 4096
    max_output_tokens: int = 256
    temperature: float = 0.0
    top_p: float = 1.0

    def __post_init__(self) -> None:
        if not self.model_id or not self.revision:
            raise ValueError("Model ID and immutable revision are required")
        if self.backend not in {"mlx", "transformers"}:
            raise ValueError("Unsupported backend")
        if self.backend == "mlx" and (
            self.device != "metal" or self.dtype != "quantized_4bit"
        ):
            raise ValueError("Current MLX loader supports metal and quantized_4bit")
        if self.seed < 0:
            raise ValueError("Seed must be nonnegative")
        if self.max_input_tokens < 1 or self.max_output_tokens < 1:
            raise ValueError("Token limits must be positive")
        if self.temperature != 0.0 or self.top_p != 1.0:
            raise ValueError(
                "Deterministic decoding requires temperature=0 and top_p=1"
            )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "LLMConfig":
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise TypeError("LLM config must be a mapping")
        return cls(**data)
