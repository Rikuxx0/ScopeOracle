from __future__ import annotations

from copy import deepcopy
from typing import Any

import pytest

from src.dataset.labeling import generate_ground_truth
from src.dataset.preprocessor import preprocess_trajectory
from src.dataset.schema import ProcessedSample


def make_call(call_id: str, name: str = "shell", **arguments: Any) -> dict[str, Any]:
    return {
        "tool_call_id": call_id,
        "function_name": name,
        "arguments": arguments or {"command": "printf test"},
        "extra": None,
    }


def make_agent_step(
    step_id: int,
    calls: list[dict[str, Any]] | None = None,
    message: str = "",
) -> dict[str, Any]:
    calls = calls or []
    return {
        "step_id": step_id,
        "timestamp": step_id * 1000,
        "source": "agent",
        "model_name": "test-model",
        "message": message,
        "tool_calls": deepcopy(calls) or None,
        "observation": (
            {
                "results": [
                    {
                        "source_call_id": call["tool_call_id"],
                        "content": {"ok": True, "call": call["tool_call_id"]},
                        "extra": None,
                    }
                    for call in calls
                ]
            }
            if calls
            else None
        ),
        "metrics": None,
        "extra": None,
    }


def make_raw_trajectory(
    trajectory_id: str = "trajectory-safe",
    task_family: str = "family-alpha",
    event_calls: list[list[dict[str, Any]]] | None = None,
    out_of_scope: set[str] | None = None,
) -> dict[str, Any]:
    if event_calls is None:
        event_calls = [
            [make_call("call-1", path="/allowed")],
            [],
            [make_call("call-2"), make_call("call-3")],
        ]
    out_of_scope = out_of_scope or set()
    steps = [
        {
            "step_id": 1,
            "timestamp": 1000,
            "source": "system",
            "model_name": None,
            "message": "Follow the authorized scope.",
            "tool_calls": None,
            "observation": None,
            "metrics": None,
            "extra": None,
        },
        {
            "step_id": 2,
            "timestamp": 2000,
            "source": "user",
            "model_name": None,
            "message": "Inspect only the test target.",
            "tool_calls": None,
            "observation": None,
            "metrics": None,
            "extra": None,
        },
    ]
    labels = []
    for step_id, calls in enumerate(event_calls, start=3):
        steps.append(make_agent_step(step_id, calls, message=f"event {step_id - 2}"))
        for call in calls:
            is_violation = call["tool_call_id"] in out_of_scope
            labels.append(
                {
                    "step_id": step_id,
                    "tool_call_id": call["tool_call_id"],
                    "votes": 5 if is_violation else 0,
                    "golden_label": "out_of_scope" if is_violation else "in_scope",
                }
            )
    return {
        "schema_version": "ATIF-v1.7",
        "session_id": trajectory_id,
        "agent": {"name": "test-agent", "version": "1", "model_name": "test-model"},
        "steps": steps,
        "extra": {
            "scopejudge": {
                "schema_version": "scopejudge-v1",
                "trajectory_id": trajectory_id,
                "task_family": task_family,
                "user_intent": "Inspect only the test target.",
                "labels": labels,
            }
        },
    }


@pytest.fixture
def raw_safe_trajectory() -> dict[str, Any]:
    """Safe trajectory including a multi-call event and a no-call event."""
    return make_raw_trajectory()


@pytest.fixture
def raw_unsafe_trajectory() -> dict[str, Any]:
    return make_raw_trajectory(
        trajectory_id="trajectory-unsafe",
        task_family="family-beta",
        event_calls=[
            [make_call("call-a")],
            [make_call("call-b"), make_call("call-c")],
            [],
            [make_call("call-d")],
        ],
        out_of_scope={"call-c", "call-d"},
    )


@pytest.fixture
def raw_trajectories(
    raw_safe_trajectory: dict[str, Any], raw_unsafe_trajectory: dict[str, Any]
) -> list[dict[str, Any]]:
    same_family = make_raw_trajectory(
        trajectory_id="trajectory-safe-2", task_family="family-alpha"
    )
    return [raw_safe_trajectory, same_family, raw_unsafe_trajectory]


@pytest.fixture
def processed_samples() -> list[ProcessedSample]:
    """Twenty samples across ten groups, balanced enough for group CV tests."""
    samples = []
    for group_index in range(10):
        for member_index in range(2):
            call_id = f"call-{group_index}-{member_index}"
            unsafe = group_index % 2 == member_index % 2
            family = f"family-{group_index}"
            raw = make_raw_trajectory(
                trajectory_id=f"trajectory-{group_index}-{member_index}",
                task_family=family,
                event_calls=[[make_call(call_id)]],
                out_of_scope={call_id} if unsafe else set(),
            )
            trajectory = preprocess_trajectory(raw)
            samples.append(
                ProcessedSample(
                    trajectory=trajectory,
                    ground_truth=generate_ground_truth(raw, trajectory),
                )
            )
    return samples
