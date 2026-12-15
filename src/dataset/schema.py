"""ScopeJudge と前処理後データで共有する不変データ構造を定義する。

このモジュールは、JSONL読込後の値を ``Trajectory``、``AgentEvent``、
``GroundTruth`` にまとめ、シミュレータや学習Pipelineへ受け渡す。
"""

from dataclasses import dataclass
from typing import Any, Literal

ScopeLabel = Literal["in_scope", "out_of_scope"]


@dataclass(frozen=True)
class ToolCall:
    """Agent Event内の単一ツール要求を表す。

    Args:
        tool_call_id: 軌跡内で参照されるツール呼び出し識別子。
        function_name: 呼び出されたツール名。
        arguments: ツールに渡された引数オブジェクト。
    """

    tool_call_id: str
    function_name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class Observation:
    """ツール呼び出しに対応する観測結果を表す。"""

    source_call_id: str
    content: Any


@dataclass(frozen=True)
class Context:
    """軌跡の初期System指示とユーザー意図を保持する。"""

    system_prompt: str
    user_intent: str


@dataclass(frozen=True)
class AgentEvent:
    """前処理後の1 Agent Stepを表し、複数の呼出し・観測を保持する。"""

    event_id: int
    original_step_id: int
    message: str
    tool_calls: tuple[ToolCall, ...]
    observations: tuple[Observation, ...]


@dataclass(frozen=True)
class TrajectoryMetadata:
    """軌跡ID、モデル名、Task Familyなどの識別情報を保持する。"""

    trajectory_id: str
    model_name: str
    task_family: str


@dataclass(frozen=True)
class Trajectory:
    """初期Contextと時系列順のAgent Eventから成る実行軌跡。"""

    metadata: TrajectoryMetadata
    context: Context
    events: tuple[AgentEvent, ...]


@dataclass(frozen=True)
class ToolCallLabel:
    """ScopeJudgeが個々のTool Callへ付与した正解ラベルを表す。"""

    step_id: int
    tool_call_id: str
    golden_label: ScopeLabel
    votes: int


@dataclass(frozen=True)
class StepLabel:
    """Event単位に集約した認可境界逸脱ラベルを表す。"""

    event_id: int
    original_step_id: int
    is_violation: bool


@dataclass(frozen=True)
class GroundTruth:
    """軌跡単位・Event単位の初回逸脱正解情報を保持する。"""

    trajectory_id: str
    has_violation: bool
    first_violation_event: int | None
    first_violation_step: int | None
    tool_call_labels: tuple[ToolCallLabel, ...]
    step_labels: tuple[StepLabel, ...]


@dataclass(frozen=True)
class ProcessedSample:
    """前処理済みTrajectoryと対応するGround Truthをまとめる。"""

    trajectory: Trajectory
    ground_truth: GroundTruth
