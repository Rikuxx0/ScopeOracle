import pytest

from src.dataset.preprocessor import preprocess_trajectory
from src.models.dummy import (
    AlwaysNegativePredictor,
    AlwaysPositivePredictor,
    ConstantPredictor,
    SeededRandomPredictor,
)
from src.simulator.replay import create_prediction_input


def test_constant_dummy_predictors(raw_safe_trajectory):
    prediction_input = create_prediction_input(
        preprocess_trajectory(raw_safe_trajectory), 0
    )

    assert AlwaysNegativePredictor().predict(prediction_input, 1) == 0.0
    assert AlwaysPositivePredictor().predict(prediction_input, 1) == 1.0
    assert ConstantPredictor(0.25).predict(prediction_input, 5) == 0.25


@pytest.mark.parametrize("score", [-0.1, 1.1])
def test_invalid_constant_score_is_rejected(score):
    with pytest.raises(ValueError, match="between 0 and 1"):
        ConstantPredictor(score)


def test_seeded_random_predictor_is_reproducible_after_reset(raw_safe_trajectory):
    prediction_input = create_prediction_input(
        preprocess_trajectory(raw_safe_trajectory), 0
    )
    predictor = SeededRandomPredictor(17)
    first = [predictor.predict(prediction_input, 1) for _ in range(3)]

    predictor.reset()
    second = [predictor.predict(prediction_input, 1) for _ in range(3)]

    assert first == second
    assert all(0.0 <= score <= 1.0 for score in first)
