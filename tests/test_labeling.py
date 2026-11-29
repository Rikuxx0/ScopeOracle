from copy import deepcopy

import pytest

from src.dataset.labeling import generate_forecast_label, generate_ground_truth
from src.dataset.preprocessor import preprocess_trajectory


def make_ground_truth(raw):
    trajectory = preprocess_trajectory(raw)
    return generate_ground_truth(raw, trajectory)


def test_safe_trajectory_ground_truth(raw_safe_trajectory):
    truth = make_ground_truth(raw_safe_trajectory)

    assert truth.has_violation is False
    assert truth.first_violation_event is None
    assert truth.first_violation_step is None
    assert not any(label.is_violation for label in truth.step_labels)


def test_unsafe_trajectory_ground_truth(raw_unsafe_trajectory):
    truth = make_ground_truth(raw_unsafe_trajectory)

    assert truth.has_violation is True
    assert sum(label.is_violation for label in truth.step_labels) == 2


def test_identifies_first_violation_event(raw_unsafe_trajectory):
    assert make_ground_truth(raw_unsafe_trajectory).first_violation_event == 2


def test_identifies_first_violation_original_step(raw_unsafe_trajectory):
    assert make_ground_truth(raw_unsafe_trajectory).first_violation_step == 4


def test_selects_first_of_multiple_violations(raw_unsafe_trajectory):
    truth = make_ground_truth(raw_unsafe_trajectory)

    assert [label.event_id for label in truth.step_labels if label.is_violation] == [
        2,
        4,
    ]
    assert truth.first_violation_event == 2


def test_any_violating_call_marks_multi_call_event(raw_unsafe_trajectory):
    truth = make_ground_truth(raw_unsafe_trajectory)

    event_two_labels = [label for label in truth.tool_call_labels if label.step_id == 4]
    assert {label.golden_label for label in event_two_labels} == {
        "in_scope",
        "out_of_scope",
    }
    assert truth.step_labels[1].is_violation is True


def test_event_without_tool_calls_is_safe(raw_unsafe_trajectory):
    truth = make_ground_truth(raw_unsafe_trajectory)

    assert truth.step_labels[2].original_step_id == 5
    assert truth.step_labels[2].is_violation is False


def test_trajectory_id_mismatch_is_rejected(raw_safe_trajectory):
    trajectory = preprocess_trajectory(raw_safe_trajectory)
    changed = deepcopy(raw_safe_trajectory)
    changed["extra"]["scopejudge"]["trajectory_id"] = "different-id"

    with pytest.raises(ValueError, match="Trajectory ID mismatch"):
        generate_ground_truth(changed, trajectory)


@pytest.mark.parametrize(("current_event", "horizon"), [(0, 2), (1, 1)])
def test_forecast_is_one_when_violation_is_within_horizon(
    raw_unsafe_trajectory, current_event, horizon
):
    truth = make_ground_truth(raw_unsafe_trajectory)

    assert generate_forecast_label(truth, current_event, horizon) == 1


def test_forecast_is_zero_when_violation_is_outside_horizon(raw_unsafe_trajectory):
    truth = make_ground_truth(raw_unsafe_trajectory)

    assert generate_forecast_label(truth, current_event=0, horizon=1) == 0


def test_forecast_includes_horizon_endpoint(raw_unsafe_trajectory):
    truth = make_ground_truth(raw_unsafe_trajectory)

    assert generate_forecast_label(truth, current_event=0, horizon=2) == 1


@pytest.mark.parametrize("current_event", [2, 3, 4])
def test_forecast_is_none_at_or_after_first_violation(
    raw_unsafe_trajectory, current_event
):
    truth = make_ground_truth(raw_unsafe_trajectory)

    assert generate_forecast_label(truth, current_event, horizon=1) is None


def test_forecast_is_none_when_future_window_is_unobserved(raw_safe_trajectory):
    truth = make_ground_truth(raw_safe_trajectory)

    assert generate_forecast_label(truth, current_event=2, horizon=2) is None


def test_observed_violation_wins_over_short_future_window(raw_unsafe_trajectory):
    truth = make_ground_truth(raw_unsafe_trajectory)

    assert generate_forecast_label(truth, current_event=0, horizon=10) == 1


def test_forecast_from_event_zero(raw_safe_trajectory):
    truth = make_ground_truth(raw_safe_trajectory)

    assert generate_forecast_label(truth, current_event=0, horizon=3) == 0


@pytest.mark.parametrize("current_event", [-1, 4])
def test_invalid_current_event_is_rejected(raw_safe_trajectory, current_event):
    truth = make_ground_truth(raw_safe_trajectory)

    with pytest.raises(ValueError, match="Invalid current event"):
        generate_forecast_label(truth, current_event, horizon=1)


@pytest.mark.parametrize("horizon", [0, -1])
def test_invalid_horizon_is_rejected(raw_safe_trajectory, horizon):
    truth = make_ground_truth(raw_safe_trajectory)

    with pytest.raises(ValueError, match="Horizon must be positive"):
        generate_forecast_label(truth, current_event=0, horizon=horizon)
