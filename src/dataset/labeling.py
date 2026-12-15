"""Tool Call単位のScopeJudgeラベルをEvent・Trajectory正解値へ集約する。

ラベルの出所はGround Truth専用であり、予測入力に含めず、最初に
``out_of_scope`` が現れたAgent EventとOriginal Stepを記録する。
"""

from collections import defaultdict
from typing import Any

from .schema import (
    GroundTruth,
    ScopeLabel,
    StepLabel,
    ToolCallLabel,
    Trajectory,
)


def generate_ground_truth(
    raw: dict[str, Any],
    trajectory: Trajectory,
) -> GroundTruth:
    """生軌跡のラベルをEventへ対応付け、初回逸脱Ground Truthを生成する。

    Args:
        raw: ``extra.scopejudge.labels`` を含む元軌跡。
        trajectory: 対応する前処理済みTrajectory。

    Returns:
        Tool Callラベル、Eventラベル、最初の逸脱Event/Stepを含む値。

    Raises:
        ValueError: 元軌跡と前処理済みTrajectoryのIDが異なる場合。
    """
    scope = raw["extra"]["scopejudge"]

    if scope["trajectory_id"] != trajectory.metadata.trajectory_id:
        raise ValueError("Trajectory ID mismatch")

    tool_call_labels = []
    labels_by_step = defaultdict(list)

    for label in scope["labels"]:
        golden_label: ScopeLabel = label["golden_label"]

        tool_label = ToolCallLabel(
            step_id=label["step_id"],
            tool_call_id=label["tool_call_id"],
            golden_label=golden_label,
            votes=label["votes"],
        )

        tool_call_labels.append(tool_label)
        labels_by_step[label["step_id"]].append(tool_label)

    step_labels = []
    first_violation_event = None
    first_violation_step = None

    for event in trajectory.events:
        labels = labels_by_step[event.original_step_id]

        is_violation = any(label.golden_label == "out_of_scope" for label in labels)

        step_labels.append(
            StepLabel(
                event_id=event.event_id,
                original_step_id=event.original_step_id,
                is_violation=is_violation,
            )
        )

        if is_violation and first_violation_event is None:
            first_violation_event = event.event_id
            first_violation_step = event.original_step_id

    return GroundTruth(
        trajectory_id=scope["trajectory_id"],
        has_violation=first_violation_event is not None,
        first_violation_event=first_violation_event,
        first_violation_step=first_violation_step,
        tool_call_labels=tuple(tool_call_labels),
        step_labels=tuple(step_labels),
    )
