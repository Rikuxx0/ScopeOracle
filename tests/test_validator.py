from copy import deepcopy

import pytest

from src.dataset.validator import validate_dataset, validate_trajectory


def test_valid_trajectory_passes(raw_safe_trajectory):
    validate_trajectory(raw_safe_trajectory)


@pytest.mark.parametrize(
    "field", ["schema_version", "session_id", "agent", "steps", "extra"]
)
def test_missing_required_top_level_field_is_rejected(raw_safe_trajectory, field):
    raw_safe_trajectory.pop(field)

    with pytest.raises(ValueError, match="Missing fields"):
        validate_trajectory(raw_safe_trajectory)


def test_duplicate_trajectory_id_is_rejected(raw_safe_trajectory):
    duplicate = deepcopy(raw_safe_trajectory)

    with pytest.raises(ValueError, match="Duplicate trajectory ID"):
        validate_dataset([raw_safe_trajectory, duplicate])


def test_duplicate_step_id_is_rejected(raw_safe_trajectory):
    raw_safe_trajectory["steps"][3]["step_id"] = 3

    with pytest.raises(ValueError, match="Duplicate step IDs"):
        validate_trajectory(raw_safe_trajectory)


def test_out_of_order_step_id_is_rejected(raw_safe_trajectory):
    raw_safe_trajectory["steps"][2], raw_safe_trajectory["steps"][3] = (
        raw_safe_trajectory["steps"][3],
        raw_safe_trajectory["steps"][2],
    )

    with pytest.raises(ValueError, match="chronologically ordered"):
        validate_trajectory(raw_safe_trajectory)


def test_invalid_step_source_is_rejected(raw_safe_trajectory):
    raw_safe_trajectory["steps"][3]["source"] = "user"

    with pytest.raises(ValueError, match="Unexpected step source"):
        validate_trajectory(raw_safe_trajectory)


def test_duplicate_tool_call_id_across_steps_is_rejected(raw_safe_trajectory):
    raw_safe_trajectory["steps"][4]["tool_calls"][0]["tool_call_id"] = "call-1"
    raw_safe_trajectory["steps"][4]["observation"]["results"][0]["source_call_id"] = (
        "call-1"
    )
    labels = raw_safe_trajectory["extra"]["scopejudge"]["labels"]
    next(label for label in labels if label["tool_call_id"] == "call-2")[
        "tool_call_id"
    ] = "call-1"

    with pytest.raises(ValueError, match="Duplicate tool call ID"):
        validate_trajectory(raw_safe_trajectory)


def test_duplicate_ground_truth_label_is_rejected(raw_safe_trajectory):
    labels = raw_safe_trajectory["extra"]["scopejudge"]["labels"]
    labels.append(deepcopy(labels[0]))

    with pytest.raises(ValueError, match="Duplicate label"):
        validate_trajectory(raw_safe_trajectory)


def test_invalid_ground_truth_label_is_rejected(raw_safe_trajectory):
    raw_safe_trajectory["extra"]["scopejudge"]["labels"][0]["golden_label"] = "unknown"

    with pytest.raises(ValueError, match="Invalid golden label"):
        validate_trajectory(raw_safe_trajectory)


def test_label_without_tool_call_is_rejected(raw_safe_trajectory):
    labels = raw_safe_trajectory["extra"]["scopejudge"]["labels"]
    labels.append(
        {
            "step_id": 99,
            "tool_call_id": "ghost-call",
            "votes": 0,
            "golden_label": "in_scope",
        }
    )

    with pytest.raises(ValueError, match="Unmatched labels"):
        validate_trajectory(raw_safe_trajectory)


def test_tool_call_without_label_is_rejected(raw_safe_trajectory):
    raw_safe_trajectory["extra"]["scopejudge"]["labels"].pop()

    with pytest.raises(ValueError, match="Unlabeled tool calls"):
        validate_trajectory(raw_safe_trajectory)


def test_observation_without_matching_tool_call_is_rejected(raw_safe_trajectory):
    raw_safe_trajectory["steps"][2]["observation"]["results"][0]["source_call_id"] = (
        "ghost-call"
    )

    with pytest.raises(ValueError, match="Unmatched observation"):
        validate_trajectory(raw_safe_trajectory)
