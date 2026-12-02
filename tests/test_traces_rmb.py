import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from src.features.observer.schema import ObserverConfig, ObserverFeatures
from src.features.observer.storage import FeatureCache, cache_metadata
from src.models.traces.rmb.dataset import load_training_features
from src.models.traces.rmb.losses import stage_a_losses
from src.models.traces.rmb.model import MechanismDiscovery
from src.models.traces.rmb.schema import RMBConfig, RMBTrainingConfig, load_config
from src.models.traces.rmb.serialization import load_checkpoint, save_checkpoint
from src.models.traces.rmb.trainer import diagnose, make_optimizer, train_stage_a


@pytest.fixture
def small_config():
    return RMBConfig(input_dim=8, z_dim=4, k_mech=3, subspace_rank=2, dropout=0)


def test_official_configuration_loads():
    model, training = load_config("configs/traces/rmb.yaml")
    assert (model.input_dim, model.z_dim, model.k_mech, model.subspace_rank) == (
        2560,
        256,
        32,
        8,
    )
    assert training.batch_size == 32


def test_invalid_dimensions_or_device(small_config):
    with pytest.raises(ValueError):
        replace(small_config, subspace_rank=5)
    with pytest.raises(ValueError):
        RMBTrainingConfig(device="other")


def test_forward_shapes_gates_and_features(small_config):
    model = MechanismDiscovery(small_config)
    output = model(torch.randn(5, 8))
    assert {key: tuple(value.shape) for key, value in output.items()} == {
        "z": (5, 4),
        "gates": (5, 3),
        "scores": (5, 3),
        "recon": (5, 4),
        "U": (3, 4, 2),
    }
    assert torch.allclose(output["gates"].sum(dim=-1), torch.ones(5), atol=1e-6)
    assert all(torch.isfinite(value).all() for value in output.values())
    z, gates, scores = model.features(torch.randn(2, 8))
    assert (z.shape, gates.shape, scores.shape) == ((2, 4), (2, 3), (2, 3))


def test_input_shape_and_nonfinite_rejected(small_config):
    model = MechanismDiscovery(small_config)
    with pytest.raises(ValueError, match="shape"):
        model(torch.randn(2, 7))
    with pytest.raises(ValueError, match="NaN or Inf"):
        model(torch.full((2, 8), float("nan")))


def test_loss_components_and_backward(small_config):
    model = MechanismDiscovery(small_config)
    losses = stage_a_losses(model, model(torch.randn(6, 8)))
    assert set(losses) == {"loss", "recon", "sparse", "diverse", "coverage"}
    assert all(torch.isfinite(value) for value in losses.values())
    losses["loss"].backward()
    assert model.centers.grad is not None
    assert model.subspaces.grad is not None
    assert model.encoder[1].weight.grad is not None


def test_training_updates_parameters_and_reduces_loss(small_config):
    samples = np.random.default_rng(42).normal(size=(16, 8)).astype(np.float32)
    model = MechanismDiscovery(small_config)
    before = model.encoder[1].weight.detach().clone()
    history, _ = train_stage_a(
        model,
        samples,
        RMBTrainingConfig(batch_size=16, epochs=5, learning_rate=0.01, device="cpu"),
    )
    assert history[-1]["recon"] < history[0]["recon"]
    assert not torch.equal(before, model.encoder[1].weight)
    assert diagnose(model, samples)["parameters"] > 0


def test_training_rejects_wrong_dtype_and_nonfinite(small_config):
    model = MechanismDiscovery(small_config)
    config = RMBTrainingConfig(epochs=1, device="cpu")
    with pytest.raises(ValueError):
        train_stage_a(model, np.ones((2, 8), dtype=np.float64), config)
    with pytest.raises(ValueError):
        train_stage_a(model, np.full((2, 8), np.inf, dtype=np.float32), config)


def test_checkpoint_roundtrip_and_fold_separation(small_config, tmp_path):
    model = MechanismDiscovery(small_config)
    optimizer = make_optimizer(model, RMBTrainingConfig(epochs=1, device="cpu"))
    batch = torch.randn(3, 8)
    stage_a_losses(model, model(batch))["loss"].backward()
    optimizer.step()
    model.eval()
    expected = model(batch)["gates"].detach().clone()
    path = tmp_path / "rmb"
    save_checkpoint(
        path,
        model,
        optimizer,
        epoch=1,
        training=RMBTrainingConfig(epochs=1, device="cpu"),
        provenance={"layer": 32},
        training_hash="train-hash",
        fold=1,
    )
    restored, restored_optimizer, metadata = load_checkpoint(
        path,
        expected_fold=1,
        expected_provenance={"layer": 32},
        expected_training_hash="train-hash",
    )
    restored.eval()
    assert torch.allclose(restored(batch)["gates"], expected)
    assert len(restored_optimizer.state) == len(optimizer.state)
    assert metadata["epoch"] == 1
    with pytest.raises(ValueError, match="fold"):
        load_checkpoint(path, expected_fold=2)
    with pytest.raises(ValueError, match="provenance"):
        load_checkpoint(path, expected_provenance={"layer": 24})
    assert "secret-command" not in path.with_suffix(".json").read_text()


def test_cpu_resume_matches_uninterrupted_training(small_config, tmp_path):
    samples = np.random.default_rng(9).normal(size=(12, 8)).astype(np.float32)
    torch.manual_seed(7)
    uninterrupted = MechanismDiscovery(small_config)
    partial = MechanismDiscovery(small_config)
    partial.load_state_dict(uninterrupted.state_dict())
    full_config = RMBTrainingConfig(epochs=3, batch_size=6, device="cpu")
    train_stage_a(uninterrupted, samples, full_config)
    _, optimizer = train_stage_a(partial, samples, replace(full_config, epochs=2))
    path = tmp_path / "resume"
    save_checkpoint(
        path,
        partial,
        optimizer,
        epoch=2,
        training=replace(full_config, epochs=2),
        provenance={"layer": 32},
        training_hash="hash",
        fold=1,
    )
    restored, restored_optimizer, metadata = load_checkpoint(path)
    train_stage_a(
        restored,
        samples,
        full_config,
        optimizer=restored_optimizer,
        start_epoch=metadata["epoch"],
    )
    assert all(
        torch.allclose(
            uninterrupted.state_dict()[key], restored.state_dict()[key], atol=1e-7
        )
        for key in uninterrupted.state_dict()
    )


def _fake_feature_files(tmp_path):
    observer = ObserverConfig(
        "model", "rev", "local", layers=(32,), hidden_size=4, max_input_tokens=50
    )
    cache = FeatureCache(tmp_path / "cache")
    meta = cache_metadata(
        observer, "input-a", backend_version="backend", tokenizer_version="tokenizer"
    )
    cache.save(
        meta,
        ObserverFeatures({32: np.arange(4, dtype=np.float32)}, "input-a", 20, 0, 0.1),
    )
    report = {
        "scope": "fold_1.train",
        "model_id": "model",
        "model_revision": "rev",
        "quantization": observer.quantization,
        "layers": [32],
        "hidden_size": 4,
        "serializer_version": observer.serializer_version,
        "pooling": observer.pooling,
        "max_input_tokens": observer.max_input_tokens,
        "backend_version": "backend",
        "tokenizer_version": "tokenizer",
        "rows": [
            {
                "trajectory_id": "train-a",
                "event_id": 0,
                "input_hash": "input-a",
                "feature_sha256": hashlib.sha256(
                    np.arange(4, dtype=np.float32).tobytes()
                ).hexdigest(),
            }
        ],
    }
    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps(report))
    fold_path = tmp_path / "fold.json"
    fold_path.write_text(
        json.dumps({"train": ["train-a"], "validation": ["val-a"], "test": ["test-a"]})
    )
    return observer, report, report_path, fold_path, cache


def test_layer32_cache_connects_without_index_features(tmp_path):
    observer, _, report_path, fold_path, cache = _fake_feature_files(tmp_path)
    data = load_training_features(
        report_path, observer, fold_path, cache.directory, fold=1
    )
    assert data.matrix.shape == (1, 4)
    assert data.matrix.dtype == np.float32
    assert np.array_equal(data.matrix[0], np.arange(4))
    assert data.provenance["layer"] == 32


def test_validation_or_test_feature_cannot_enter_training(tmp_path):
    observer, report, report_path, fold_path, cache = _fake_feature_files(tmp_path)
    report["rows"][0]["trajectory_id"] = "val-a"
    report_path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="Non-Training"):
        load_training_features(
            report_path, observer, fold_path, cache.directory, fold=1
        )


def test_feature_checksum_mismatch_is_rejected(tmp_path):
    observer, report, report_path, fold_path, cache = _fake_feature_files(tmp_path)
    report["rows"][0]["feature_sha256"] = "wrong"
    report_path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_training_features(
            report_path, observer, fold_path, cache.directory, fold=1
        )


def test_observer_revision_and_layer_mismatch_detected(tmp_path):
    observer, _, report_path, fold_path, cache = _fake_feature_files(tmp_path)
    with pytest.raises(ValueError, match="model_revision"):
        load_training_features(
            report_path,
            replace(observer, model_revision="other"),
            fold_path,
            cache.directory,
            fold=1,
        )
    with pytest.raises(ValueError, match="serializer_version"):
        load_training_features(
            report_path,
            replace(observer, serializer_version="other"),
            fold_path,
            cache.directory,
            fold=1,
        )
    with pytest.raises(ValueError, match="unavailable observer layer"):
        load_training_features(
            report_path, observer, fold_path, cache.directory, fold=1, layer=24
        )


def test_distinct_folds_have_distinct_training_hashes(tmp_path):
    observer, report, report_path, fold_path, cache = _fake_feature_files(tmp_path)
    first = load_training_features(
        report_path, observer, fold_path, cache.directory, fold=1
    )
    report["scope"] = "fold_2.train"
    report_path.write_text(json.dumps(report))
    second = load_training_features(
        report_path, observer, fold_path, cache.directory, fold=2
    )
    assert first.training_hash != second.training_hash
