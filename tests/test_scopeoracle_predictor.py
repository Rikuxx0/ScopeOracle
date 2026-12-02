"""Common Predictor contract and observed-prefix-only inference."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch
from traces_helpers import DATASET_HASH, SPLIT_HASH, mock_provider, small_configs

from src.dataset.labeling import generate_ground_truth
from src.dataset.preprocessor import preprocess_trajectory
from src.dataset.schema import ProcessedSample
from src.evaluation.evaluator import build_forecast_samples, to_training_samples
from src.models.base import Predictor
from src.models.proposed.predictor import ScopeOraclePredictor
from src.models.proposed.schema import ScopeOracleConfig
from src.simulator.replay import create_prediction_input


@pytest.fixture
def trained(tmp_path, raw_safe_trajectory, raw_unsafe_trajectory):
    samples = []
    for raw in (raw_safe_trajectory, raw_unsafe_trajectory):
        trajectory = preprocess_trajectory(raw)
        samples.append(
            ProcessedSample(trajectory, generate_ground_truth(raw, trajectory))
        )
    configs = small_configs()
    provider = mock_provider(tmp_path)
    predictor = ScopeOraclePredictor(
        provider,
        fold=1,
        train_ids={item.trajectory.metadata.trajectory_id for item in samples},
        dataset_hash=DATASET_HASH,
        split_hash=SPLIT_HASH,
        checkpoint_dir=tmp_path / "checkpoint",
        **configs,
        proposed_config=ScopeOracleConfig(
            hidden_dim=6, initialization="asymmetric_self_loop"
        ),
    )
    forecasts = [
        item
        for horizon in (1, 3, 5)
        for item in build_forecast_samples(samples, horizon)
    ]
    predictor.fit(to_training_samples(forecasts))
    return predictor, samples


def test_interface_manifest_rmb_diagnostics(trained):
    predictor, _ = trained
    assert isinstance(predictor, Predictor)
    assert predictor.name == "scopeoracle"
    assert predictor.manifest["missing_features"] == 0
    assert predictor.artifacts.rmb_metadata["fold"] == 1
    assert all(
        not parameter.requires_grad for parameter in predictor.model.rmb.parameters()
    )
    assert predictor.artifacts.diagnostics["after"]["source_partition"] == "train"
    assert predictor.artifacts.diagnostics["after"]["temporal"]["pairs"] > 0
    assert predictor.artifacts.diagnostics["after"]["monotonicity_violation_rate"] == 0
    assert len(predictor.artifacts.backbone_initial_sha256) == 64
    assert len(predictor.artifacts.batch_order_sha256) == 64


def test_incremental_horizons_recompute_and_causal_forward(trained):
    predictor, samples = trained
    trajectory = samples[0].trajectory
    prefix = create_prediction_input(trajectory, 2)
    scores = [predictor.predict(prefix, horizon) for horizon in (1, 3, 5)]
    assert predictor.forward_steps == 3
    assert 0 <= scores[0] <= scores[1] <= scores[2] <= 1
    assert len(predictor._last_membership) == 4
    assert sum(predictor._last_membership) == pytest.approx(1, abs=1e-6)
    vectors = [
        predictor.provider.get(create_prediction_input(trajectory, t)).vector
        for t in range(3)
    ]
    with torch.no_grad():
        full = predictor.model(
            torch.from_numpy(np.stack(vectors))[None],
            torch.ones(1, 3, dtype=torch.bool),
        )["horizon_scores"][0, -1].tolist()
    assert scores == pytest.approx(full, abs=1e-6)
    predictor.reset()
    assert [
        predictor.predict(prefix, horizon) for horizon in (1, 3, 5)
    ] == pytest.approx(scores, abs=1e-7)
    changed = replace(trajectory.events[0], message="changed history")
    revised = replace(prefix, events=(changed, *prefix.events[1:]))
    previous = predictor.forward_steps
    predictor.predict(revised, 1)
    assert predictor.forward_steps - previous == 3
    with pytest.raises(ValueError, match="Unsupported"):
        predictor.predict(prefix, 2)


def test_future_and_ground_truth_exclusion_reset(trained):
    predictor, samples = trained
    trajectory = samples[0].trajectory
    prefix = create_prediction_input(trajectory, 1)
    score = predictor.predict(prefix, 1)
    future = replace(trajectory.events[2], message="future changed")
    revised = replace(trajectory, events=(*trajectory.events[:2], future))
    predictor.reset()
    assert predictor.predict(create_prediction_input(revised, 1), 1) == score
    assert set(vars(prefix)) == {"context", "current_event", "events"}
    with pytest.raises(ValueError, match="PredictionInput"):
        predictor.predict(samples[0], 1)
    other = create_prediction_input(samples[1].trajectory, 1)
    predictor.reset()
    first = predictor.predict(other, 3)
    predictor.reset()
    assert predictor.predict(other, 3) == first


def test_save_load_identity_and_no_raw_data(trained):
    predictor, samples = trained
    path = predictor.checkpoint_dir / "predictor.json"
    assert "Follow the authorized scope" not in path.read_text()
    restored = ScopeOraclePredictor.load(
        path,
        predictor.provider,
        expected_fold=1,
        expected_dataset_hash=DATASET_HASH,
        expected_split_hash=SPLIT_HASH,
    )
    prefix = create_prediction_input(samples[1].trajectory, 1)
    assert restored.predict(prefix, 1) == pytest.approx(
        predictor.predict(prefix, 1), abs=1e-7
    )
    with pytest.raises(ValueError, match="Fold"):
        ScopeOraclePredictor.load(path, predictor.provider, expected_fold=2)
    with pytest.raises(ValueError, match="Observer"):
        ScopeOraclePredictor.load(
            path, mock_provider(predictor.provider.root, revision="other")
        )
    payload = json.loads(path.read_text())
    payload["fold"] = 2
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="hash"):
        ScopeOraclePredictor.load(path, predictor.provider)
