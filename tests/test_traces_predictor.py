"""TRACES-Scope predictor contract and causal incremental inference."""

import json
from dataclasses import replace

import numpy as np
import pytest
from traces_helpers import DATASET_HASH, SPLIT_HASH, mock_provider, small_configs

from src.dataset.labeling import generate_ground_truth
from src.dataset.preprocessor import preprocess_trajectory
from src.dataset.schema import ProcessedSample
from src.evaluation.evaluator import build_forecast_samples, to_training_samples
from src.models.base import Predictor
from src.models.traces.predictor import TRACESScopePredictor
from src.simulator.replay import create_prediction_input


@pytest.fixture
def trained(tmp_path, raw_safe_trajectory, raw_unsafe_trajectory):
    samples = []
    for raw in (raw_safe_trajectory, raw_unsafe_trajectory):
        trajectory = preprocess_trajectory(raw)
        samples.append(
            ProcessedSample(trajectory, generate_ground_truth(raw, trajectory))
        )
    provider = mock_provider(tmp_path)
    predictor = TRACESScopePredictor(
        provider,
        fold=1,
        train_ids={item.trajectory.metadata.trajectory_id for item in samples},
        dataset_hash=DATASET_HASH,
        split_hash=SPLIT_HASH,
        checkpoint_dir=tmp_path / "checkpoint",
        **small_configs(),
    )
    forecasts = [
        item
        for horizon in (1, 3, 5)
        for item in build_forecast_samples(samples, horizon)
    ]
    predictor.fit(to_training_samples(forecasts))
    return predictor, samples


def test_interface_training_and_rmb_frozen(trained):
    predictor, _ = trained
    assert isinstance(predictor, Predictor)
    assert predictor.name == "traces_scope"
    assert predictor.model.rmb.training is False
    assert all(
        not parameter.requires_grad for parameter in predictor.model.rmb.parameters()
    )
    assert predictor.manifest["missing_features"] == 0
    assert predictor.artifacts.rmb_metadata["fold"] == 1


def test_same_prefix_multiple_horizons_advances_once(trained):
    predictor, samples = trained
    prefix = create_prediction_input(samples[0].trajectory, 2)
    predictor.reset()
    before = predictor.forward_steps
    scores = [predictor.predict(prefix, horizon) for horizon in (1, 3, 5)]
    assert predictor.forward_steps - before == 3
    assert all(np.isfinite(score) and 0 <= score <= 1 for score in scores)
    with pytest.raises(ValueError, match="Unsupported"):
        predictor.predict(prefix, 2)


def test_incremental_recompute_and_reset(trained):
    predictor, samples = trained
    trajectory = samples[0].trajectory
    predictor.reset()
    start = predictor.forward_steps
    for t in range(3):
        predictor.predict(create_prediction_input(trajectory, t), 1)
    incremental = predictor.predict(create_prediction_input(trajectory, 2), 3)
    assert predictor.forward_steps - start == 3
    predictor.reset()
    recomputed = predictor.predict(create_prediction_input(trajectory, 2), 3)
    assert recomputed == pytest.approx(incremental, abs=1e-7)
    assert predictor.forward_steps - start == 6
    # A changed observed history forces Event 0 onward to be processed again.
    changed = replace(trajectory.events[0], message="changed observed action")
    prefix = create_prediction_input(trajectory, 2)
    revised = replace(prefix, events=(changed, *prefix.events[1:]))
    predictor.predict(revised, 1)
    assert predictor.forward_steps - start == 9


def test_future_event_cannot_change_past_or_enter_provider(trained):
    predictor, samples = trained
    trajectory = samples[0].trajectory
    prefix = create_prediction_input(trajectory, 1)
    original = predictor.predict(prefix, 1)
    future = replace(trajectory.events[2], message="future-only change")
    changed_trajectory = replace(trajectory, events=(*trajectory.events[:2], future))
    predictor.reset()
    assert (
        predictor.predict(create_prediction_input(changed_trajectory, 1), 1) == original
    )
    assert predictor._last_position == 1


def test_predictor_accepts_only_observed_prediction_input(trained):
    predictor, samples = trained
    with pytest.raises(ValueError, match="PredictionInput"):
        predictor.predict(samples[0], 1)
    prefix = create_prediction_input(samples[0].trajectory, 1)
    assert set(vars(prefix)) == {"context", "current_event", "events"}
    assert not hasattr(prefix, "ground_truth")
    assert not hasattr(prefix, "trajectory_id")


def test_reset_prevents_cross_trajectory_carryover(trained):
    predictor, samples = trained
    first = create_prediction_input(samples[0].trajectory, 2)
    second = create_prediction_input(samples[1].trajectory, 1)
    predictor.predict(first, 1)
    predictor.reset()
    after_reset = predictor.predict(second, 3)
    predictor.reset()
    fresh = predictor.predict(second, 3)
    assert after_reset == pytest.approx(fresh, abs=1e-7)


def test_training_partition_rejection(tmp_path, trained):
    predictor, samples = trained
    forecast = build_forecast_samples(samples[:1], 1)
    with pytest.raises(ValueError, match="different Fold Training"):
        predictor.fit(to_training_samples(forecast))
    another = TRACESScopePredictor(
        mock_provider(tmp_path),
        fold=2,
        train_ids={"unrelated"},
        dataset_hash=DATASET_HASH,
        split_hash=SPLIT_HASH,
        checkpoint_dir=tmp_path / "other",
        **small_configs(),
    )
    with pytest.raises(ValueError, match="out-of-partition"):
        another.fit_processed(samples)


def test_save_load_match_and_identity_rejection(trained, tmp_path):
    predictor, samples = trained
    path = predictor.checkpoint_dir / "predictor.json"
    predictor.save(path)
    original_text = path.read_text()
    assert "printf" not in original_text
    assert "Follow the authorized scope" not in original_text
    restored = TRACESScopePredictor.load(
        path,
        predictor.provider,
        expected_fold=1,
        expected_dataset_hash=DATASET_HASH,
        expected_split_hash=SPLIT_HASH,
        device="auto",
    )
    prefix = create_prediction_input(samples[1].trajectory, 1)
    assert restored.predict(prefix, 1) == pytest.approx(
        predictor.predict(prefix, 1), abs=1e-7
    )
    with pytest.raises(ValueError, match="Fold"):
        TRACESScopePredictor.load(path, predictor.provider, expected_fold=2)
    with pytest.raises(ValueError, match="Dataset"):
        TRACESScopePredictor.load(
            path, predictor.provider, expected_dataset_hash="x" * 64
        )
    with pytest.raises(ValueError, match="Observer"):
        TRACESScopePredictor.load(path, mock_provider(tmp_path, revision="other"))
    body = json.loads(original_text)
    body["fold"] = 2
    path.write_text(json.dumps(body))
    with pytest.raises(ValueError, match="hash"):
        TRACESScopePredictor.load(path, predictor.provider)


def test_monotonicity_counts_and_amounts(trained):
    predictor, _ = trained
    predictor._diagnostic_scores = {
        "a": (0.8, 0.3, 0.4),
        "b": (0.1, 0.3, 0.2),
        "c": (0.1, 0.2, 0.3),
    }
    result = predictor.monotonicity()
    assert result["h1_gt_h3"] == 1
    assert result["h3_gt_h5"] == 1
    assert result["any_violation"] == 2
    assert result["violation_rate"] == pytest.approx(2 / 3)
    assert result["mean_violation_amount"] == pytest.approx(0.2)
    assert result["max_violation_amount"] == pytest.approx(0.5)
