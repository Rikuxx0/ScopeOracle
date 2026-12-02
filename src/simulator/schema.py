from dataclasses import dataclass

from src.dataset.schema import AgentEvent, Context


@dataclass(frozen=True)
class PredictionInput:
    """Leakage-safe model input containing only the observed trace prefix."""

    context: Context
    current_event: int
    events: tuple[AgentEvent, ...]
