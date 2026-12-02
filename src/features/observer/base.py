"""Backend-independent observer contract and validation."""

import time
from abc import ABC, abstractmethod

import numpy as np

from src.simulator.schema import PredictionInput

from .schema import ObserverConfig, ObserverFeatures
from .serializer import (
    COMPRESSED_SERIALIZER_VERSION,
    SERIALIZER_VERSION,
    serialize_for_config,
)


def last_valid_token(hidden: np.ndarray, attention_mask: np.ndarray) -> np.ndarray:
    if (
        hidden.ndim != 3
        or hidden.shape[0] != 1
        or attention_mask.shape != hidden.shape[:2]
    ):
        raise ValueError("Expected [1, tokens, hidden] and matching attention mask")
    indices = np.flatnonzero(attention_mask[0])
    if not len(indices):
        raise ValueError("No unmasked tokens")
    return np.asarray(hidden[0, indices[-1], :], dtype=np.float32)


class Observer(ABC):
    def __init__(self, config: ObserverConfig, tokenizer) -> None:
        if config.serializer_version not in {
            SERIALIZER_VERSION,
            COMPRESSED_SERIALIZER_VERSION,
        }:
            raise ValueError("Unsupported serializer version")
        self.config = config
        self.tokenizer = tokenizer

    @abstractmethod
    def forward_selected(self, token_ids: tuple[int, ...]) -> dict[int, np.ndarray]:
        """Return only selected last-token vectors; no generated text."""

    def extract(self, prefix: PredictionInput) -> ObserverFeatures:
        serialized = serialize_for_config(
            prefix,
            self.tokenizer,
            self.config.max_input_tokens,
            self.config.serializer_version,
        )
        start = time.perf_counter()
        vectors = self.forward_selected(serialized.token_ids)
        seconds = time.perf_counter() - start
        if set(vectors) != set(self.config.layers):
            raise ValueError("Observer returned the wrong layers")
        normalized = {}
        for layer, vector in vectors.items():
            array = np.asarray(vector, dtype=np.float32)
            if array.shape != (self.config.hidden_size,) or not np.all(
                np.isfinite(array)
            ):
                raise ValueError("Invalid or nonfinite hidden-state vector")
            normalized[layer] = array
        return ObserverFeatures(
            normalized,
            serialized.input_hash,
            serialized.input_tokens,
            serialized.dropped_events,
            seconds,
        )
