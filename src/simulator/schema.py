"""学習・推論へ渡す因果的な観測PrefixのSchemaを定義する。"""

from dataclasses import dataclass

from src.dataset.schema import AgentEvent, Context


@dataclass(frozen=True)
class PredictionInput:
    """将来情報を含まない観測済み軌跡Prefixの予測入力。

    ``current_event=t`` のとき ``events`` はEvent 0からt-1までを保持する。
    Ground Truth、未来Event、Trajectory IDやTask Familyは入力に含めない。
    """

    context: Context
    current_event: int
    events: tuple[AgentEvent, ...]
