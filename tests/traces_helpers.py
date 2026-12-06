"""Synthetic Observer fixtures that never access the real dataset or an LLM."""

import hashlib

import numpy as np

from src.features.observer.feature_provider import FeatureProvider
from src.features.observer.schema import ObserverConfig

DATASET_HASH = "d" * 64
SPLIT_HASH = "s" * 64


def mock_provider(tmp_path, *, revision="test-revision", encoder=None):
    observer = ObserverConfig(
        model_id="mock-observer",
        model_revision=revision,
        local_model="no-model",
        layers=(32,),
        hidden_size=8,
        max_input_tokens=128,
    )
    if encoder is None:

        def encoder(prefix):
            digest = hashlib.sha256(repr(prefix).encode()).digest()
            return np.array(
                [value / 127.5 - 1 for value in digest[:8]], dtype=np.float32
            )

    return FeatureProvider(
        observer,
        mode="mock",
        root=tmp_path,
        mock_encoder=encoder,
    )
