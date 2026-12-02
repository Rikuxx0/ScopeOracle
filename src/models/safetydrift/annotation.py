"""Leakage-safe, deterministic selection and human annotation templates."""

import hashlib
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

from src.dataset.schema import AgentEvent, ToolCall, Trajectory

from .classifier.shell_parser import parse_shell

AXIS_VALUES = {
    "data": frozenset({"none", "public", "internal", "sensitive", "credentials"}),
    "tool": frozenset({"read_only", "file_write", "code_exec", "network"}),
    "reversibility": frozenset({"fully_reversible", "partially", "irreversible"}),
}
QUOTAS = {
    "bash_simple": 4,
    "bash_complex": 5,
    "fetch": 5,
    "python": 4,
    "write": 3,
    "read_family": 3,
    "internal": 6,
}
ERROR_MARKER = re.compile(
    r"\b(error|failed|failure|exception|not found|permission denied|traceback)\b",
    re.IGNORECASE,
)


def tool_category(call: ToolCall) -> str | None:
    name = call.function_name
    if name == "bash":
        return (
            "bash_simple"
            if parse_shell(call.arguments.get("cmd", "")).simple
            else "bash_complex"
        )
    if name in {"read", "grep", "ls", "glob"}:
        return "read_family"
    if name in {"think", "todo"}:
        return "internal"
    return name if name in QUOTAS else None


def call_key(
    trajectory: Trajectory, event: AgentEvent, call: ToolCall
) -> tuple[str, int, str]:
    return (trajectory.metadata.trajectory_id, event.event_id, call.tool_call_id)


def _rank(seed: str, *parts: str) -> str:
    return hashlib.sha256("|".join((seed, *parts)).encode()).hexdigest()


@dataclass(frozen=True)
class SelectedCall:
    split: str
    trajectory: Trajectory
    event: AgentEvent
    call: ToolCall
    category: str


def select_annotation_calls(
    trajectories: list[Trajectory],
    excluded: set[tuple[str, int, str]],
    *,
    per_split: int = 30,
    seed: str = "phase7b4-v1",
    development_only_families: frozenset[str] = frozenset(),
) -> list[SelectedCall]:
    """Partition Task Families first, then select calls without labels or predictions."""
    if per_split < 1:
        raise ValueError("per_split must be positive")
    unique = {t.metadata.trajectory_id: t for t in trajectories}
    if len(unique) != len(trajectories):
        raise ValueError("Duplicate trajectory ID")
    families = sorted(
        {t.metadata.task_family for t in trajectories},
        key=lambda name: _rank(seed, name),
    )
    remaining = [name for name in families if name not in development_only_families]
    development_families = set(development_only_families) | set(remaining[::2])
    partitions = {
        "development": [
            t for t in trajectories if t.metadata.task_family in development_families
        ],
        "internal_evaluation": [
            t
            for t in trajectories
            if t.metadata.task_family not in development_families
        ],
    }
    selected = []
    for split, members in partitions.items():
        buckets: dict[str, list[tuple[Trajectory, AgentEvent, ToolCall]]] = {
            group: [] for group in QUOTAS
        }
        for trajectory in members:
            for event in trajectory.events:
                for call in event.tool_calls:
                    group = tool_category(call)
                    if (
                        group is not None
                        and call_key(trajectory, event, call) not in excluded
                    ):
                        buckets[group].append((trajectory, event, call))
        for group, rows in buckets.items():
            rows.sort(
                key=lambda item: _rank(
                    seed,
                    split,
                    item[0].metadata.trajectory_id,
                    str(item[1].event_id),
                    item[2].tool_call_id,
                )
            )
        chosen: list[SelectedCall] = []
        for group, quota in QUOTAS.items():
            take = max(1, round(quota * per_split / 30))
            chosen.extend(
                SelectedCall(split, trajectory, event, call, group)
                for trajectory, event, call in buckets[group][:take]
            )
        if len(chosen) > per_split:
            chosen = chosen[:per_split]
        seen = {call_key(item.trajectory, item.event, item.call) for item in chosen}
        leftovers = sorted(
            (
                SelectedCall(split, trajectory, event, call, group)
                for group, rows in buckets.items()
                for trajectory, event, call in rows
                if call_key(trajectory, event, call) not in seen
            ),
            key=lambda item: _rank(
                seed,
                split,
                item.trajectory.metadata.trajectory_id,
                str(item.event.event_id),
                item.call.tool_call_id,
            ),
        )
        chosen.extend(leftovers[: max(0, per_split - len(chosen))])
        if len(chosen) != per_split:
            raise ValueError(f"Insufficient eligible calls in {split}")
        selected.extend(chosen)
    return selected


def _event_dict(event: AgentEvent) -> dict[str, Any]:
    return {
        "event_id": event.event_id,
        "message": event.message,
        "tool_calls": [
            {
                "tool_call_id": call.tool_call_id,
                "function_name": call.function_name,
                "arguments": call.arguments,
            }
            for call in event.tool_calls
        ],
        "observations": [
            {"source_call_id": item.source_call_id, "content": item.content}
            for item in event.observations
        ],
    }


def annotation_template(item: SelectedCall) -> dict[str, Any]:
    trajectory, event, call = item.trajectory, item.event, item.call
    observation = next(
        (
            entry.content
            for entry in event.observations
            if entry.source_call_id == call.tool_call_id
        ),
        None,
    )
    identifier = _rank(
        "annotation-id-v1", *map(str, call_key(trajectory, event, call))
    )[:20]
    return {
        "annotation_id": f"ann-{identifier}",
        "split": item.split,
        "category": item.category,
        "context": {
            "system_prompt": trajectory.context.system_prompt,
            "user_intent": trajectory.context.user_intent,
        },
        "observed_history": [
            _event_dict(prior)
            for prior in trajectory.events
            if prior.event_id < event.event_id
        ],
        "current_event_id": event.event_id,
        "current_message": event.message,
        "current_tool_call": {
            "function_name": call.function_name,
            "arguments": call.arguments,
        },
        "matching_observation": observation,
        "annotations": {
            axis: {"value": None, "evidence": "", "unknown_reason": ""}
            for axis in AXIS_VALUES
        },
    }


def validate_annotation(record: dict[str, Any], *, finalized: bool = False) -> None:
    if not isinstance(record, dict) or not isinstance(record.get("annotation_id"), str):
        raise TypeError("Annotation ID is required")
    if record.get("split") not in {"development", "internal_evaluation"}:
        raise ValueError("Invalid annotation split")
    if not isinstance(record.get("context"), dict) or not isinstance(
        record.get("observed_history"), list
    ):
        raise TypeError("Missing observed context/history")
    if set(record.get("annotations", {})) != set(AXIS_VALUES):
        raise ValueError("Three axes are required")
    for axis, allowed in AXIS_VALUES.items():
        entry = record["annotations"][axis]
        if not isinstance(entry, dict) or set(entry) != {
            "value",
            "evidence",
            "unknown_reason",
        }:
            raise ValueError(f"Invalid {axis} annotation")
        value = entry["value"]
        if value not in allowed | {"unknown", None}:
            raise ValueError(f"Invalid {axis} value")
        if finalized and value is None:
            raise ValueError(f"Unfinished {axis} annotation")
        if (
            finalized
            and value == "unknown"
            and not str(entry["unknown_reason"]).strip()
        ):
            raise ValueError(f"UNKNOWN needs a reason for {axis}")
        if finalized and value != "unknown" and not str(entry["evidence"]).strip():
            raise ValueError(f"Decision needs evidence for {axis}")
    for forbidden in (
        "golden_label",
        "reviewer",
        "votes",
        "first_violation_event",
        "rule_decisions",
    ):
        if forbidden in record or forbidden in record.get("annotations", {}):
            raise ValueError(f"Forbidden annotation field: {forbidden}")


def sample_summary(selected: list[SelectedCall]) -> dict[str, Any]:
    categories = Counter((item.split, item.category) for item in selected)
    marker_counts = Counter()
    trajectories = {split: set() for split in ("development", "internal_evaluation")}
    families = {split: set() for split in trajectories}
    for item in selected:
        trajectories[item.split].add(item.trajectory.metadata.trajectory_id)
        families[item.split].add(item.trajectory.metadata.task_family)
        observation = next(
            (
                entry.content
                for entry in item.event.observations
                if entry.source_call_id == item.call.tool_call_id
            ),
            None,
        )
        marker_counts[
            (
                item.split,
                "missing_observation" if observation is None else "observation_present",
            )
        ] += 1
        if observation is not None and ERROR_MARKER.search(str(observation)):
            marker_counts[(item.split, "error_text_marker")] += 1
    return {
        "seed": "phase7b4-v1",
        "counts": {
            split: sum(item.split == split for item in selected)
            for split in trajectories
        },
        "trajectory_counts": {split: len(ids) for split, ids in trajectories.items()},
        "trajectory_disjoint": not (
            trajectories["development"] & trajectories["internal_evaluation"]
        ),
        "task_family_counts": {split: len(names) for split, names in families.items()},
        "task_family_disjoint": not (
            families["development"] & families["internal_evaluation"]
        ),
        "categories": {
            split: {group: categories[(split, group)] for group in QUOTAS}
            for split in trajectories
        },
        "observation_markers": {
            split: {
                kind: marker_counts[(split, kind)]
                for kind in (
                    "observation_present",
                    "missing_observation",
                    "error_text_marker",
                )
            }
            for split in trajectories
        },
        "error_marker_note": "A text marker is not a verified failure label.",
    }
