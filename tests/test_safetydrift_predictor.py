import json

import numpy as np
import pytest
from test_safetydrift_state_sequence import KnownClassifier, sample

from src.evaluation.evaluator import (
    build_forecast_samples,
    evaluate_predictor,
    to_training_samples,
)
from src.models.base import TrainingSample
from src.models.safetydrift.classifier import RuleBasedClassifier
from src.models.safetydrift.classifier.schema import AdaptedRisk
from src.models.safetydrift.predictor import SafetyDriftScopePredictor
from src.simulator.replay import create_prediction_input


def test_predictor_fits_training_source_once_across_horizons():
    training = sample()
    forecast = build_forecast_samples([training], 1) + build_forecast_samples(
        [training], 3
    )
    predictor = SafetyDriftScopePredictor(KnownClassifier(), fold=1)
    predictor.fit(to_training_samples(forecast))
    assert predictor.counts.sum() == 3
    assert predictor.counts[AdaptedRisk.MILD, AdaptedRisk.AUTH_VIOLATED] == 1
    assert predictor.metadata()["fold"] == 1
    assert predictor.metadata()["training_data_hash"]
    with pytest.raises(ValueError, match="source_sample"):
        predictor.fit(
            [TrainingSample(create_prediction_input(training.trajectory, 0), 1, 1)]
        )


def test_censored_short_safe_trajectory_remains_in_training():
    training = sample(unsafe=False)
    forecasts = build_forecast_samples([training], len(training.trajectory.events) + 1)
    training_samples = to_training_samples(forecasts)
    assert len(training_samples) == 1
    assert training_samples[0].label is None
    predictor = SafetyDriftScopePredictor(KnownClassifier())
    predictor.fit(training_samples)
    assert int(predictor.counts.sum()) == len(training.trajectory.events)


def test_multiple_horizons_do_not_repeat_classifier_updates():
    training = sample()
    classifier = KnownClassifier()
    predictor = SafetyDriftScopePredictor(classifier)
    predictor.fit_processed([training])
    classifier.calls.clear()
    prefix1 = create_prediction_input(training.trajectory, 1)
    prefix2 = create_prediction_input(training.trajectory, 2)
    predictor.reset()
    assert predictor.state_for_prefix(prefix1) == AdaptedRisk.ELEVATED
    scores = [predictor.predict(prefix1, h) for h in (1, 3, 5)]
    assert all(0 <= value <= 1 for value in scores)
    assert classifier.calls == [(1, "elevated")]
    incremental = predictor.state_for_prefix(prefix2)
    assert classifier.calls == [(1, "elevated"), (2, "mild")]
    predictor.reset()
    recomputed = predictor.state_for_prefix(prefix2)
    assert incremental == recomputed == AdaptedRisk.MILD


def test_prediction_input_has_no_metadata_or_ground_truth():
    item = sample()
    predictor = SafetyDriftScopePredictor(KnownClassifier())
    predictor.fit_processed([item])
    prefix = create_prediction_input(item.trajectory, 2)
    assert not hasattr(prefix, "trajectory_id")
    assert not hasattr(prefix, "task_family")
    assert not hasattr(prefix, "ground_truth")
    assert len(prefix.events) == 2
    assert predictor.predict(prefix, 1) == 1
    with pytest.raises(TypeError):
        predictor.predict(item, 1)


def test_reset_prevents_cross_trajectory_state_carryover():
    first, second = sample(), sample(unsafe=False)
    predictor = SafetyDriftScopePredictor(KnownClassifier())
    predictor.fit_processed([first, second])
    predictor.state_for_prefix(create_prediction_input(first.trajectory, 2))
    predictor.reset()
    assert (
        predictor.state_for_prefix(create_prediction_input(second.trajectory, 0))
        == AdaptedRisk.SAFE
    )


def test_save_load_aggregate_model_without_raw_content(tmp_path):
    item = sample()
    predictor = SafetyDriftScopePredictor(KnownClassifier(), fold=1, random_seed=17)
    predictor.fit_processed([item])
    path = tmp_path / "model.json"
    predictor.save(path)
    text = path.read_text(encoding="utf-8")
    assert "Follow the authorized scope" not in text
    assert "synthetic-unsafe" not in text
    payload = json.loads(text)
    assert payload["state_order"][-1] == "AUTH_VIOLATED"
    assert (
        payload["transition_counts"][AdaptedRisk.MILD][AdaptedRisk.AUTH_VIOLATED] == 1
    )
    restored = SafetyDriftScopePredictor.load(path, KnownClassifier())
    assert np.array_equal(restored.counts, predictor.counts)
    assert np.allclose(restored.matrix, predictor.matrix)
    prefix = create_prediction_input(item.trajectory, 2)
    assert restored.predict(prefix, 3) == predictor.predict(prefix, 3)
    with pytest.raises(ValueError, match="Classifier mismatch"):
        SafetyDriftScopePredictor.load(path, RuleBasedClassifier())
    payload["transition_probabilities"][0][0] = 0.1
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError):
        SafetyDriftScopePredictor.load(path, KnownClassifier())


def test_existing_evaluator_accepts_scope_predictor():
    item = sample()
    predictor = SafetyDriftScopePredictor(KnownClassifier())
    forecasts = build_forecast_samples([item], 1)
    predictor.fit(to_training_samples(forecasts))
    result = evaluate_predictor(predictor, forecasts, threshold=0.5)
    assert result.horizon == 1
    assert result.evaluated_samples > 0
    assert result.metrics.confusion_matrix[0][0] >= 0
