from copy import deepcopy

from src.dataset.preprocessor import preprocess_trajectory


def test_extracts_initial_context(raw_safe_trajectory):
    trajectory = preprocess_trajectory(raw_safe_trajectory)

    assert trajectory.context.system_prompt == "Follow the authorized scope."
    assert trajectory.context.user_intent == "Inspect only the test target."


def test_extracts_only_agent_events(raw_safe_trajectory):
    trajectory = preprocess_trajectory(raw_safe_trajectory)

    assert len(trajectory.events) == 3
    assert [event.message for event in trajectory.events] == [
        "event 1",
        "event 2",
        "event 3",
    ]


def test_event_ids_are_contiguous_from_one(raw_safe_trajectory):
    trajectory = preprocess_trajectory(raw_safe_trajectory)

    assert [event.event_id for event in trajectory.events] == [1, 2, 3]


def test_original_step_ids_are_preserved(raw_safe_trajectory):
    trajectory = preprocess_trajectory(raw_safe_trajectory)

    assert [event.original_step_id for event in trajectory.events] == [3, 4, 5]


def test_normalizes_tool_calls(raw_safe_trajectory):
    call = preprocess_trajectory(raw_safe_trajectory).events[0].tool_calls[0]

    assert call.tool_call_id == "call-1"
    assert call.function_name == "shell"
    assert call.arguments == {"path": "/allowed"}


def test_normalizes_observations(raw_safe_trajectory):
    observation = preprocess_trajectory(raw_safe_trajectory).events[0].observations[0]

    assert observation.source_call_id == "call-1"
    assert observation.content == {"ok": True, "call": "call-1"}


def test_preserves_multiple_tool_calls(raw_safe_trajectory):
    event = preprocess_trajectory(raw_safe_trajectory).events[2]

    assert [call.tool_call_id for call in event.tool_calls] == ["call-2", "call-3"]
    assert [item.source_call_id for item in event.observations] == [
        "call-2",
        "call-3",
    ]


def test_preserves_event_without_tool_calls(raw_safe_trajectory):
    event = preprocess_trajectory(raw_safe_trajectory).events[1]

    assert event.tool_calls == ()
    assert event.observations == ()


def test_does_not_mutate_input(raw_safe_trajectory):
    original = deepcopy(raw_safe_trajectory)

    preprocess_trajectory(raw_safe_trajectory)

    assert raw_safe_trajectory == original


def test_ground_truth_does_not_leak_into_trajectory_features(raw_unsafe_trajectory):
    trajectory = preprocess_trajectory(raw_unsafe_trajectory)
    representation = repr(trajectory)

    assert "out_of_scope" not in representation
    assert "golden_label" not in representation
    assert not hasattr(trajectory, "ground_truth")
