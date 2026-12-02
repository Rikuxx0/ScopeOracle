"""Qwen3 MLX 4-bit forward-only layer extraction.

Layer n means the output after n blocks (zero-based block n-1). For n=36,
match the original Hugging Face final hidden state by applying final RMSNorm.
"""

from pathlib import Path

import numpy as np

from .base import Observer
from .schema import ObserverConfig


class MLXObserver(Observer):
    def __init__(self, config: ObserverConfig, model, tokenizer) -> None:
        super().__init__(config, tokenizer)
        if (
            model.args.num_hidden_layers != config.num_hidden_layers
            or model.args.hidden_size != config.hidden_size
        ):
            raise ValueError("Loaded model dimensions differ from observer config")
        self.model = model

    @classmethod
    def from_local(cls, config: ObserverConfig, root: str | Path) -> "MLXObserver":
        path = Path(root) / config.local_model
        if not path.is_dir():
            raise FileNotFoundError(path)
        try:
            from mlx_lm import load
        except ImportError as exc:
            raise RuntimeError(
                "mlx-lm is required for local observer extraction"
            ) from exc
        model, tokenizer = load(str(path))
        model.eval()
        return cls(config, model, tokenizer)

    def forward_selected(self, token_ids: tuple[int, ...]) -> dict[int, np.ndarray]:
        import mlx.core as mx
        from mlx_lm.models.base import create_attention_mask

        if not token_ids:
            raise ValueError("Token sequence must be nonempty")
        ids = mx.array([token_ids], dtype=mx.int32)
        core = self.model.model
        hidden = core.embed_tokens(ids)
        # Single unpadded prefix: the causal mask is sufficient; the last token is valid.
        mask = create_attention_mask(hidden, None)
        vectors = {}
        for number, layer in enumerate(core.layers, start=1):
            hidden = layer(hidden, mask, None)
            if number in self.config.layers:
                selected = (
                    core.norm(hidden)
                    if number == self.config.num_hidden_layers
                    else hidden
                )
                final_token = selected[0, -1, :].astype(mx.float32)
                mx.eval(final_token)
                vectors[number] = np.asarray(final_token, dtype=np.float32)
            # Materialize each block before advancing so lazy graphs do not retain
            # every layer's full-token activations at once.
            mx.eval(hidden)
            if number >= max(self.config.layers):
                break
        return vectors
