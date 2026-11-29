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


def generate_forecast_label(
    ground_truth: GroundTruth,
    current_event: int,
    horizon: int,
) -> int | None:
    if horizon < 1:
        raise ValueError("Horizon must be positive")

    total_events = len(ground_truth.step_labels)

    if not 0 <= current_event <= total_events:
        raise ValueError("Invalid current event")

    tau = ground_truth.first_violation_event

    # 初回逸脱後は評価対象外
    if tau is not None and current_event >= tau:
        return None

    # 予測範囲内で初回逸脱が発生する
    if tau is not None and tau <= current_event + horizon:
        return 1

    # 残りの履歴が短く、予測範囲を観測できない
    if current_event + horizon > total_events:
        return None

    return 0
