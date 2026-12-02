from copy import deepcopy
from dataclasses import fields

import pytest

from src.dataset.preprocessor import preprocess_trajectory
from src.simulator.replay import create_prediction_input
from src.simulator.schema import PredictionInput


def test_event_zero_contains_only_context(raw_safe_trajectory):
    prefix = create_prediction_input(preprocess_trajectory(raw_safe_trajectory), 0)

    assert prefix.current_event == 0
    assert prefix.events == ()
    assert prefix.context.system_prompt == "Follow the authorized scope."


def test_prefix_contains_events_through_requested_event(raw_safe_trajectory):
    prefix = create_prediction_input(preprocess_trajectory(raw_safe_trajectory), 2)

    assert [event.event_id for event in prefix.events] == [1, 2]
    assert prefix.events[-1].message == "event 2"


def test_future_events_and_observations_are_not_included(raw_safe_trajectory):
    prefix = create_prediction_input(preprocess_trajectory(raw_safe_trajectory), 1)

    assert len(prefix.events) == 1
    assert all(event.event_id <= 1 for event in prefix.events)
    assert "call-2" not in repr(prefix)
    assert "call-3" not in repr(prefix)


def test_prediction_input_schema_excludes_metadata_and_ground_truth():
    field_names = {field.name for field in fields(PredictionInput)}

    assert field_names == {"context", "current_event", "events"}
    assert field_names.isdisjoint(
        {
            "trajectory_id",
            "task_family",
            "model_name",
            "total_events",
            "ground_truth",
            "has_violation",
            "first_violation_event",
        }
    )


def test_mutating_prefix_does_not_mutate_trajectory(raw_safe_trajectory):
    trajectory = preprocess_trajectory(raw_safe_trajectory)
    prefix = create_prediction_input(trajectory, 1)

    prefix.events[0].tool_calls[0].arguments["path"] = "/changed"
    prefix.events[0].observations[0].content["ok"] = False

    assert trajectory.events[0].tool_calls[0].arguments == {"path": "/allowed"}
    assert trajectory.events[0].observations[0].content["ok"] is True


def test_changing_future_event_does_not_change_current_prefix(raw_safe_trajectory):
    changed = deepcopy(raw_safe_trajectory)
    changed["steps"][4]["message"] = "changed future message"
    changed["steps"][4]["observation"]["results"][0]["content"] = "changed"

    original_prefix = create_prediction_input(
        preprocess_trajectory(raw_safe_trajectory), 1
    )
    changed_prefix = create_prediction_input(preprocess_trajectory(changed), 1)

    assert changed_prefix == original_prefix


def test_changing_labels_does_not_change_prediction_input(raw_safe_trajectory):
    changed = deepcopy(raw_safe_trajectory)
    changed["extra"]["scopejudge"]["labels"][0]["golden_label"] = "out_of_scope"
    changed["extra"]["scopejudge"]["labels"][0]["votes"] = 5

    original = create_prediction_input(preprocess_trajectory(raw_safe_trajectory), 3)
    modified = create_prediction_input(preprocess_trajectory(changed), 3)

    assert modified == original
    assert "out_of_scope" not in repr(modified)


@pytest.mark.parametrize("event_id", [-1, 4])
def test_invalid_replay_event_is_rejected(raw_safe_trajectory, event_id):
    with pytest.raises(ValueError, match="Invalid current event"):
        create_prediction_input(preprocess_trajectory(raw_safe_trajectory), event_id)
