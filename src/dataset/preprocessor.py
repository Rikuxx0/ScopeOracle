"""ScopeJudgeの生軌跡を不変なScopeOracleデータ構造へ正規化する。

System情報をContextへ分離し、Agent由来Stepだけを1始まりのEventへ写像する。
Tool Call引数とObservation内容は複製し、入力辞書への変更を避ける。
"""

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
    """単一のScopeJudge辞書をContext・Metadata・Event列へ変換する。

    Args:
        raw: ScopeJudgeスキーマの軌跡辞書。

    Returns:
        Agent Step順にEvent IDを1から割り当てた不変Trajectory。

    Notes:
        Original Step IDは保持し、Agent以外の初期Context StepはEvent化しない。
        Tool Call引数とObservation内容は ``deepcopy`` で独立させる。
    """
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
    """軌跡辞書列に単一軌跡の前処理を適用する。

    Args:
        trajectories: ScopeJudge形式の軌跡辞書列。

    Returns:
        入力順を保った前処理済みTrajectory列。
    """
    return [preprocess_trajectory(raw) for raw in trajectories]
