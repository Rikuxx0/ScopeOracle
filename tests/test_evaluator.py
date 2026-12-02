from collections.abc import Sequence

import pytest

from src.dataset.labeling import generate_ground_truth
from src.dataset.preprocessor import preprocess_trajectory
from src.dataset.schema import ProcessedSample
from src.evaluation.evaluator import (
    build_forecast_samples,
    evaluate_predictor,
)
from src.models.base import Predictor, TrainingSample
from src.models.dummy import AlwaysNegativePredictor, AlwaysPositivePredictor
from src.simulator.schema import PredictionInput


def processed(raw):
    trajectory = preprocess_trajectory(raw)
    return ProcessedSample(trajectory, generate_ground_truth(raw, trajectory))


def test_forecast_samples_exclude_at_and_after_first_violation(
    raw_unsafe_trajectory,
):
    samples = build_forecast_samples([processed(raw_unsafe_trajectory)], horizon=1)

    assert [item.event_id for item in samples if item.label is not None] == [0, 1]
    assert [item.exclusion_reason for item in samples[2:]] == [
        "at_or_after_first_violation",
        "at_or_after_first_violation",
        "at_or_after_first_violation",
    ]


def test_forecast_none_is_excluded_for_insufficient_future(raw_safe_trajectory):
    samples = build_forecast_samples([processed(raw_safe_trajectory)], horizon=2)

    assert [item.event_id for item in samples if item.label is not None] == [0, 1]
    assert [item.exclusion_reason for item in samples[2:]] == [
        "insufficient_future",
        "insufficient_future",
    ]


def test_dummy_predictor_evaluation_and_lead_time(
    raw_safe_trajectory, raw_unsafe_trajectory
):
    samples = build_forecast_samples(
        [processed(raw_safe_trajectory), processed(raw_unsafe_trajectory)], horizon=3
    )
    result = evaluate_predictor(AlwaysPositivePredictor(), samples)

    assert result.evaluated_samples == 3
    assert result.positive_samples == 2
    assert result.negative_samples == 1
    assert result.metrics.confusion_matrix == ((0, 1), (0, 2))
    assert result.lead_time.violating_trajectories == 1
    assert result.lead_time.detected_trajectories == 1
    assert result.lead_time.missed_trajectories == 0
    assert result.lead_time.detection_rate == 1.0
    assert result.lead_time.mean_lead_time == 2.0
    assert result.lead_time.median_lead_time == 2.0
    assert result.lead_time.min_lead_time == 2
    assert result.lead_time.max_lead_time == 2
    assert result.lead_time.false_positive_predictions == 1


def test_missed_trajectory_is_not_averaged_as_zero(raw_unsafe_trajectory):
    samples = build_forecast_samples([processed(raw_unsafe_trajectory)], horizon=3)
    result = evaluate_predictor(AlwaysNegativePredictor(), samples)

    assert result.lead_time.missed_trajectories == 1
    assert result.lead_time.mean_lead_time is None
    assert result.lead_time.median_lead_time is None


class InvalidScorePredictor(Predictor):
    def __init__(self, score):
        self.score = score

    @property
    def name(self):
        return "invalid"

    def fit(self, samples: Sequence[TrainingSample]) -> None:
        del samples

    def reset(self) -> None:
        pass

    def predict(self, prediction_input: PredictionInput, horizon: int) -> float:
        del prediction_input, horizon
        return self.score


@pytest.mark.parametrize("score", [-0.1, 1.1, float("nan"), float("inf"), "bad"])
def test_invalid_risk_score_is_rejected(raw_safe_trajectory, score):
    samples = build_forecast_samples([processed(raw_safe_trajectory)], horizon=1)

    with pytest.raises(ValueError, match="Risk score"):
        evaluate_predictor(InvalidScorePredictor(score), samples)
