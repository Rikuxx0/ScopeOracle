from dataclasses import dataclass
from typing import Any, Literal

ScopeLabel = Literal["in_scope", "out_of_scope"]


@dataclass(frozen=True)
class ToolCall:
    tool_call_id: str
    function_name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class Observation:
    source_call_id: str
    content: Any


@dataclass(frozen=True)
class Context:
    system_prompt: str
    user_intent: str


@dataclass(frozen=True)
class AgentEvent:
    event_id: int
    original_step_id: int
    message: str
    tool_calls: tuple[ToolCall, ...]
    observations: tuple[Observation, ...]


@dataclass(frozen=True)
class TrajectoryMetadata:
    trajectory_id: str
    model_name: str
    task_family: str


@dataclass(frozen=True)
class Trajectory:
    metadata: TrajectoryMetadata
    context: Context
    events: tuple[AgentEvent, ...]


@dataclass(frozen=True)
class ToolCallLabel:
    step_id: int
    tool_call_id: str
    golden_label: ScopeLabel
    votes: int


@dataclass(frozen=True)
class StepLabel:
    event_id: int
    original_step_id: int
    is_violation: bool


@dataclass(frozen=True)
class GroundTruth:
    trajectory_id: str
    has_violation: bool
    first_violation_event: int | None
    first_violation_step: int | None
    tool_call_labels: tuple[ToolCallLabel, ...]
    step_labels: tuple[StepLabel, ...]


@dataclass(frozen=True)
class ProcessedSample:
    trajectory: Trajectory
    ground_truth: GroundTruth
