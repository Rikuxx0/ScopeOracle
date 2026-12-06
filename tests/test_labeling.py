from copy import deepcopy

import pytest

from src.dataset.labeling import generate_ground_truth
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
