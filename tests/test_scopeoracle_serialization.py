"""Safetensors checkpoint roundtrip and identity checks."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from traces_helpers import small_configs

from src.models.proposed.model import initialize_fair_pair
from src.models.proposed.schema import ScopeOracleConfig
from src.models.proposed.serialization import load_checkpoint, save_checkpoint
from src.models.proposed.trainer import train_scopeoracle
from src.models.traces.rmb.model import MechanismDiscovery
from src.models.traces.stage_b.dataset import TrajectorySequence


def test_checkpoint_roundtrip_optimizer_and_rejections(tmp_path):
    configs = small_configs()
    stage = configs["stage_b_config"]
    _, model = initialize_fair_pair(
        MechanismDiscovery(configs["rmb_config"]),
        stage,
        ScopeOracleConfig(
            hidden_dim=stage.hidden_size, initialization="asymmetric_self_loop"
        ),
        seed=7,
    )
    training = replace(configs["stage_b_training"], epochs=1)
    sequence = TrajectorySequence(
        "train-1",
        np.ones((2, 8), dtype=np.float32),
        (0, 1),
        np.ones((2, 3), dtype=np.float32),
        np.ones((2, 3), dtype=np.bool_),
    )
    _, optimizer = train_scopeoracle(model, [sequence], {"train-1"}, training)
    base = tmp_path / "checkpoint"
    metadata = save_checkpoint(
        base,
        model,
        optimizer,
        fold=1,
        seed=7,
        epoch=1,
        observer_provenance={"model_id": "mock"},
        rmb_weights_sha256="a" * 64,
        training_data_hash="b" * 64,
        training=training,
    )
    loaded, restored_optimizer, restored = load_checkpoint(
        base,
        expected_fold=1,
        expected_provenance={"model_id": "mock"},
        expected_rmb_sha256="a" * 64,
        expected_training_hash="b" * 64,
    )
    x = torch.from_numpy(sequence.features).unsqueeze(0)
    mask = torch.ones(1, 2, dtype=torch.bool)
    with torch.no_grad():
        assert torch.allclose(
            model(x, mask)["horizon_scores"],
            loaded(x, mask)["horizon_scores"],
            atol=1e-7,
        )
    assert len(restored_optimizer.state) == len(optimizer.state)
    assert restored["weights_sha256"] == metadata["weights_sha256"]
    with pytest.raises(ValueError, match="fold"):
        load_checkpoint(base, expected_fold=2)
    with pytest.raises(ValueError, match="rmb_weights_sha256"):
        load_checkpoint(base, expected_rmb_sha256="c" * 64)
    with pytest.raises(ValueError, match="Training|training_data_hash"):
        load_checkpoint(base, expected_training_hash="c" * 64)
    weights = base.with_suffix(".safetensors")
    weights.write_bytes(weights.read_bytes() + b"x")
    with pytest.raises(ValueError, match="hash"):
        load_checkpoint(base)
