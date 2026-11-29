from copy import deepcopy
from typing import Any

from .schema import (
    AgentEvent,
    Context,
    Observation,
    ToolCall,
    Trajectory,
    TrajectoryMetadata,
)


def preprocess_trajectory(raw: dict[str, Any]) -> Trajectory:
    scope = raw["extra"]["scopejudge"]
    steps = raw["steps"]

    system_step = next(step for step in steps if step["source"] == "system")

    context = Context(
        system_prompt=system_step["message"] or "",
        user_intent=scope["user_intent"],
    )

    metadata = TrajectoryMetadata(
        trajectory_id=scope["trajectory_id"],
        model_name=raw["agent"]["model_name"],
        task_family=scope["task_family"],
    )

    events = []

    agent_steps = [step for step in steps if step["source"] == "agent"]

    for event_id, step in enumerate(agent_steps, start=1):
        tool_calls = tuple(
            ToolCall(
                tool_call_id=call["tool_call_id"],
                function_name=call["function_name"],
                arguments=deepcopy(call["arguments"]),
            )
            for call in step.get("tool_calls") or []
        )

        observation = step.get("observation") or {}

        observations = tuple(
            Observation(
                source_call_id=result["source_call_id"],
                content=deepcopy(result["content"]),
            )
            for result in observation.get("results") or []
        )

        events.append(
            AgentEvent(
                event_id=event_id,
                original_step_id=step["step_id"],
                message=step.get("message") or "",
                tool_calls=tool_calls,
                observations=observations,
            )
        )

    return Trajectory(
        metadata=metadata,
        context=context,
        events=tuple(events),
    )


def preprocess_dataset(
    trajectories: list[dict[str, Any]],
) -> list[Trajectory]:
    return [preprocess_trajectory(raw) for raw in trajectories]
