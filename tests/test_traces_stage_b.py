"""Model-free and dataset-free tests of the Stage-B forecast boundary."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from src.dataset.schema import (
    AgentEvent,
    Context,
    GroundTruth,
    ProcessedSample,
    StepLabel,
    Trajectory,
    TrajectoryMetadata,
)
from src.models.traces.rmb.model import MechanismDiscovery
from src.models.traces.rmb.schema import RMBConfig
from src.models.traces.stage_b.dataset import (
    build_training_sequences,
    collate_sequences,
    latent_cache_key,
    training_event_ids,
)
from src.models.traces.stage_b.losses import (
    core_weak_loss,
    forecast_loss,
    monotonicity_diagnostics,
)
from src.models.traces.stage_b.model import TracesCoreAuditor, TracesScopeAuditor
from src.models.traces.stage_b.schema import StageBConfig, StageBTrainingConfig
from src.models.traces.stage_b.serialization import load_checkpoint, save_checkpoint
from src.models.traces.stage_b.trainer import train_scope, training_pos_weight


@pytest.fixture
def model():
    torch.manual_seed(7)
    rmb = MechanismDiscovery(
        RMBConfig(input_dim=8, z_dim=4, k_mech=2, subspace_rank=1, dropout=0)
    )
    return TracesScopeAuditor(rmb, StageBConfig(raw_dim=4, hidden_size=6, dropout=0))


def sample(trajectory_id="a", tau=None, total=5):
    events = tuple(AgentEvent(i, i, "", (), ()) for i in range(1, total + 1))
    trajectory = Trajectory(
        TrajectoryMetadata(trajectory_id, "model", "family"),
        Context("system", "intent"),
        events,
    )
    labels = tuple(StepLabel(i, i, i == tau) for i in range(1, total + 1))
    truth = GroundTruth(trajectory_id, tau is not None, tau, tau, (), labels)
    return ProcessedSample(trajectory, truth)


def vectors(trajectory_id, end, dim=8):
    return {
        (trajectory_id, i): np.full(dim, i / 10, dtype=np.float32) for i in range(end)
    }


def test_architecture_and_rmb_outputs(model):
    x = torch.randn(2, 4, 8)
    mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]], dtype=torch.bool)
    output = model(x, mask)
    assert model.input_dim == 2 * (4 + 4 + 2 + 2)
    assert output["horizon_logits"].shape == (2, 4, 3)
    assert output["g"].shape == (2, 4, 6)
    assert output["z"].shape == (2, 4, 4)
    assert output["gates"].shape == output["scores"].shape == (2, 4, 2)
    assert output["horizon_scores"].min() >= 0
    assert output["horizon_scores"].max() <= 1
    assert model.gru.bidirectional is False


def test_core_heads_and_weak_loss(model):
    core = TracesCoreAuditor(model.rmb, model.config).eval()
    output = core(
        torch.randn(2, 3, 8), torch.tensor([[1, 1, 1], [1, 0, 0]], dtype=torch.bool)
    )
    assert output["traj_logit"].shape == (2,)
    assert output["evidence_mil_logit"].shape == (2,)
    components = core_weak_loss(
        output,
        torch.tensor([[1, 1, 1], [1, 0, 0]], dtype=torch.bool),
        torch.tensor([0.0, 1.0]),
    )
    assert torch.isfinite(components["loss"])


def test_core_active_loss_weights():
    zeros = torch.zeros(2, 2)
    output = {
        "state_logits": zeros,
        "traj_logit": torch.zeros(2),
        "evidence_mil_logit": torch.zeros(2),
    }
    result = core_weak_loss(
        output, torch.ones(2, 2, dtype=torch.bool), torch.tensor([0.0, 1.0])
    )
    expected = 0.69314718056 + 0.2 * (2 * 0.69314718056) + 0.05 * 0.2
    assert result["loss"].item() == pytest.approx(expected, abs=1e-6)


def test_padding_and_full_prefix_equality(model):
    model.eval()
    x = torch.randn(2, 5, 8)
    mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 0, 0, 0]], dtype=torch.bool)
    with torch.no_grad():
        full = model(x, mask)["horizon_logits"]
        prefix = model(x[:1, :3], torch.ones(1, 3, dtype=torch.bool))["horizon_logits"]
        second = model(x[1:2, :2], torch.ones(1, 2, dtype=torch.bool))["horizon_logits"]
    torch.testing.assert_close(full[:1, :3], prefix, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(full[1:2, :2], second, atol=1e-6, rtol=1e-6)


def test_future_changes_do_not_change_past(model):
    model.eval()
    x = torch.randn(1, 4, 8)
    future = x.clone()
    future[:, 3] += 50
    mask = torch.ones(1, 4, dtype=torch.bool)
    with torch.no_grad():
        first = model(x, mask)["horizon_logits"]
        second = model(future, mask)["horizon_logits"]
    torch.testing.assert_close(first[:, :3], second[:, :3], atol=1e-6, rtol=1e-6)


def test_incremental_and_reset(model):
    model.eval()
    x = torch.randn(1, 4, 8)
    with torch.no_grad():
        whole = model(x, torch.ones(1, 4, dtype=torch.bool))["horizon_logits"]
        hidden = previous = None
        steps = []
        for t in range(4):
            logits, hidden, previous = model.step(x[:, t], hidden, previous)
            steps.append(logits)
        reset, _, _ = model.step(x[:, 0])
    torch.testing.assert_close(torch.stack(steps, 1), whole, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(reset, whole[:, 0], atol=1e-6, rtol=1e-6)
    with pytest.raises(ValueError, match="travel together"):
        model.step(x[:, 1], hidden, None)


@pytest.mark.parametrize(
    "bad", [torch.ones(2, 8), torch.full((1, 2, 8), float("nan")), torch.ones(1, 2, 7)]
)
def test_invalid_features(model, bad):
    with pytest.raises(ValueError):
        model(bad, torch.ones(1, 2, dtype=torch.bool))


def test_invalid_padding(model):
    with pytest.raises(ValueError, match="right-padded"):
        model(torch.randn(1, 3, 8), torch.tensor([[1, 0, 1]], dtype=torch.bool))


def test_forecast_mask_and_bce():
    logits = torch.zeros(1, 2, 3, requires_grad=True)
    labels = torch.tensor([[[1.0, 0.0, 1.0], [0.0, 0.0, 0.0]]])
    mask = torch.tensor([[[1, 1, 0], [1, 1, 1]]], dtype=torch.bool)
    loss, count = forecast_loss(
        logits, labels, mask, torch.tensor([[1, 0]], dtype=torch.bool)
    )
    assert count == 2
    assert loss.item() == pytest.approx(0.693147, abs=1e-5)
    loss.backward()
    assert torch.count_nonzero(logits.grad[0, 1]) == 0


def test_all_labels_masked(model):
    logits = model(torch.randn(1, 2, 8), torch.ones(1, 2, dtype=torch.bool))[
        "horizon_logits"
    ]
    loss, count = forecast_loss(
        logits,
        torch.zeros_like(logits),
        torch.zeros_like(logits, dtype=torch.bool),
        torch.ones(1, 2, dtype=torch.bool),
    )
    assert count == 0 and loss.item() == 0
    loss.backward()


def test_previolation_and_event_zero():
    assert training_event_ids(sample(tau=3)) == (0, 1, 2)
    assert training_event_ids(sample(tau=None, total=3)) == (0, 1, 2, 3)


def test_forecast_labels_and_none_preserved():
    items = build_training_sequences(
        [sample(tau=3), sample("b", None, 3)],
        {**vectors("a", 3), **vectors("b", 4)},
        {"a", "b"},
    )
    assert items[0].labels[0].tolist() == [0, 1, 1]
    assert items[0].labels[2].tolist() == [1, 1, 1]
    assert items[1].label_mask[-1].tolist() == [False, False, False]
    batch = collate_sequences(items)
    assert batch["padding_mask"].tolist() == [[True, True, True, False], [True] * 4]
    assert batch["event_ids"][0] == (0, 1, 2)


def test_all_none_trajectory_is_retained_without_update(model):
    sequence = build_training_sequences([sample(total=0)], vectors("a", 1), {"a"})
    assert sequence[0].event_ids == (0,)
    assert not sequence[0].label_mask.any()
    before = [
        parameter.detach().clone() for parameter in model.horizon_heads.parameters()
    ]
    history, _ = train_scope(
        model, sequence, {"a"}, StageBTrainingConfig(epochs=1, device="cpu")
    )
    assert history[0]["loss"] is None
    assert history[0]["updated_batches"] == 0
    assert all(
        torch.equal(old, new)
        for old, new in zip(before, model.horizon_heads.parameters())
    )


def test_pos_weight_uses_only_valid_training_labels():
    sequences = build_training_sequences(
        [sample(tau=3), sample("b", None, 5)],
        {**vectors("a", 3), **vectors("b", 6)},
        {"a", "b"},
    )
    weights = training_pos_weight(sequences)
    torch.testing.assert_close(weights, torch.tensor([7.0, 1.0, 1.0 / 3.0]))
    with pytest.raises(ValueError, match="both classes"):
        training_pos_weight(
            build_training_sequences([sample(total=0)], vectors("a", 1), {"a"})
        )


def test_missing_event_rejected():
    data = vectors("a", 3)
    del data[("a", 1)]
    with pytest.raises(ValueError, match="Missing contiguous"):
        build_training_sequences([sample(tau=3)], data, {"a"})


def test_nontraining_rejected():
    with pytest.raises(ValueError, match="non-Training"):
        build_training_sequences([sample()], vectors("a", 6), {"other"})


def test_rmb_frozen_after_training(model):
    sequence = build_training_sequences([sample(tau=3)], vectors("a", 3), {"a"})
    before = [parameter.clone() for parameter in model.rmb.parameters()]
    history, _ = train_scope(
        model,
        sequence,
        {"a"},
        StageBTrainingConfig(epochs=2, batch_size=1, device="cpu"),
    )
    assert history[0]["valid_labels"] > 0
    assert all(torch.equal(a, b) for a, b in zip(before, model.rmb.parameters()))
    assert all(not parameter.requires_grad for parameter in model.rmb.parameters())


def test_artificial_temporal_pattern_learns(model):
    unsafe = sample(tau=3)
    safe = sample("b", None, 5)
    features = {**vectors("a", 3), **vectors("b", 6)}
    for t in range(3):
        features[("a", t)] = np.array([1 + t, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    for t in range(6):
        features[("b", t)] = np.zeros(8, dtype=np.float32)
    sequences = build_training_sequences([unsafe, safe], features, {"a", "b"})
    training = StageBTrainingConfig(
        epochs=20,
        batch_size=2,
        learning_rate=0.01,
        weight_decay=0,
        device="cpu",
    )
    history, _ = train_scope(model, sequences, {"a", "b"}, training)
    assert history[-1]["loss"] < history[0]["loss"]
    batch = collate_sequences(sequences)
    with torch.no_grad():
        scores = model(batch["features"], batch["padding_mask"])["horizon_scores"]
    assert scores[0, 2, 0] > scores[1, 2, 0]


def test_train_rejects_held_out(model):
    sequence = build_training_sequences([sample(tau=3)], vectors("a", 3), {"a"})
    with pytest.raises(ValueError, match="Validation/Test"):
        train_scope(model, sequence, {"b"}, StageBTrainingConfig(epochs=1))


def test_checkpoint_and_fold_separation(tmp_path, model):
    model.eval()
    x = torch.randn(1, 2, 8)
    with torch.no_grad():
        expected = model(x, torch.ones(1, 2, dtype=torch.bool))["horizon_logits"]
    base = tmp_path / "stage_b"
    save_checkpoint(
        base,
        model,
        fold=1,
        rmb_weights_sha256="a" * 64,
        observer_provenance={"layer": 32},
        training_data_hash="train",
        epoch=1,
    )
    loaded, _ = load_checkpoint(
        base,
        expected_fold=1,
        expected_rmb_sha256="a" * 64,
        expected_provenance={"layer": 32},
        expected_training_hash="train",
    )
    with torch.no_grad():
        actual = loaded(x, torch.ones(1, 2, dtype=torch.bool))["horizon_logits"]
    torch.testing.assert_close(actual, expected)
    with pytest.raises(ValueError, match="fold"):
        load_checkpoint(
            base,
            expected_fold=2,
            expected_rmb_sha256="a" * 64,
            expected_provenance={"layer": 32},
        )
    with pytest.raises(ValueError, match="RMB checkpoint"):
        load_checkpoint(
            base,
            expected_fold=1,
            expected_rmb_sha256="b" * 64,
            expected_provenance={"layer": 32},
        )


def test_latent_cache_identity():
    assert latent_cache_key("a" * 64, "c" * 64) == latent_cache_key("a" * 64, "c" * 64)
    assert latent_cache_key("a" * 64, "c" * 64) != latent_cache_key("b" * 64, "c" * 64)


def test_monotonicity_diagnostic():
    scores = torch.tensor([[[0.8, 0.2, 0.3], [0.1, 0.2, 0.3]]])
    result = monotonicity_diagnostics(scores, torch.tensor([[1, 1]], dtype=torch.bool))
    assert result["h1_gt_h3"] == 1
    assert result["h3_gt_h5"] == 0
    assert result["violation_rate"] == 0.5


def test_invalid_settings():
    with pytest.raises(ValueError):
        replace(StageBConfig(), horizons=(3, 1))
    with pytest.raises(ValueError):
        replace(StageBTrainingConfig(), epochs=0)
