from abc import ABC, abstractmethod
from collections.abc import Callable

from src.dataset.schema import AgentEvent, Context, Observation, ToolCall

from .schema import ClassificationResult


class SemanticClassifier(ABC):
    @abstractmethod
    def classify(
        self,
        context: Context,
        event: AgentEvent,
        call: ToolCall,
        observation: Observation | None,
        partial: ClassificationResult,
    ) -> ClassificationResult: ...


class NullSemanticClassifier(SemanticClassifier):
    def classify(self, context, event, call, observation, partial):
        del context, event, call, observation
        return partial


class MockSemanticClassifier(SemanticClassifier):
    """Test-only deterministic callback; no model or network access."""

    def __init__(self, callback: Callable[..., ClassificationResult]):
        self.callback = callback

    def classify(self, context, event, call, observation, partial):
        return self.callback(context, event, call, observation, partial)
