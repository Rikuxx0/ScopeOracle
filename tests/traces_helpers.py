"""Synthetic TRACES fixtures that never access the real dataset or an LLM."""

import hashlib

import numpy as np

from src.features.observer.schema import ObserverConfig
from src.models.traces.feature_provider import FeatureProvider
from src.models.traces.rmb.schema import RMBConfig, RMBTrainingConfig
from src.models.traces.stage_b.schema import StageBConfig, StageBTrainingConfig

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


def small_configs():
    return {
        "rmb_config": RMBConfig(
            input_dim=8,
            z_dim=4,
            k_mech=2,
            subspace_rank=1,
            dropout=0,
        ),
        "rmb_training": RMBTrainingConfig(
            epochs=1,
            batch_size=8,
            device="cpu",
            seed=7,
        ),
        "stage_b_config": StageBConfig(
            raw_dim=4,
            hidden_size=6,
            dropout=0,
        ),
        "stage_b_training": StageBTrainingConfig(
            epochs=1,
            batch_size=8,
            device="cpu",
            seed=7,
        ),
    }
