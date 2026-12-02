"""Masked trajectory training, provenance boundaries, and optimizer behavior."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from traces_helpers import small_configs

from src.models.proposed.model import initialize_fair_pair
from src.models.proposed.schema import ScopeOracleConfig
from src.models.proposed.trainer import train_scopeoracle, trainable_parameter_names
from src.models.traces.rmb.model import MechanismDiscovery
from src.models.traces.stage_b.dataset import TrajectorySequence


def _setup():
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
    sequences = []
    for index, length in enumerate((4, 2)):
        features = np.zeros((length, 8), dtype=np.float32)
        if index == 0:
            features[:, 0] = [0, 1, 2, 3]
        labels = np.zeros((length, 3), dtype=np.float32)
        if index == 0:
            labels[-2:, :] = 1
        mask = np.ones_like(labels, dtype=np.bool_)
        mask[-1, -1] = False
        sequences.append(
            TrajectorySequence(
                f"train-{index}", features, tuple(range(length)), labels, mask
            )
        )
    return (
        model,
        sequences,
        replace(
            configs["stage_b_training"], epochs=3, batch_size=2, learning_rate=0.01
        ),
    )


def test_trainable_parameters_and_training_updates():
    model, sequences, config = _setup()
    before_rmb = {name: value.clone() for name, value in model.rmb.state_dict().items()}
    names = trainable_parameter_names(model)
    assert any(name.startswith("raw_proj") for name in names)
    assert any(name.startswith("gru") for name in names)
    assert any(name.startswith("forecast_head.state_estimator") for name in names)
    assert "forecast_head.transition.logits" in names
    assert not any(name.startswith("rmb") for name in names)
    history, optimizer = train_scopeoracle(
        model, sequences, {item.trajectory_id for item in sequences}, config
    )
    assert len(history) == 3
    assert all(item["valid_labels"] == 16 for item in history)
    assert all(item["updated_batches"] == 1 for item in history)
    assert history[-1]["loss"] < history[0]["loss"]
    assert all(value > 0 for value in history[0]["first_batch_gradient_norms"].values())
    assert len(optimizer.state) > 0
    assert all(
        torch.equal(value, model.rmb.state_dict()[name])
        for name, value in before_rmb.items()
    )


def test_all_masked_batch_does_not_update_parameters():
    model, sequences, config = _setup()
    masked = [
        replace(item, label_mask=np.zeros_like(item.label_mask)) for item in sequences
    ]
    before = {name: value.clone() for name, value in model.state_dict().items()}
    history, optimizer = train_scopeoracle(
        model, masked, {item.trajectory_id for item in masked}, config
    )
    assert all(
        item["updated_batches"] == 0 and item["loss"] is None for item in history
    )
    assert len(optimizer.state) == 0
    assert all(
        torch.equal(value, model.state_dict()[name]) for name, value in before.items()
    )


def test_nontraining_trajectory_rejected():
    model, sequences, config = _setup()
    with pytest.raises(ValueError, match="Validation/Test"):
        train_scopeoracle(model, sequences, {"train-0"}, config)
