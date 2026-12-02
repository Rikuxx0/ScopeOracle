from abc import ABC, abstractmethod

from src.dataset.schema import AgentEvent, Context, Observation, ToolCall

from .schema import ClassificationResult


class ActionClassifier(ABC):
    @abstractmethod
    def classify(
        self,
        context: Context,
        event: AgentEvent,
        call: ToolCall,
        observation: Observation | None,
    ) -> ClassificationResult: ...
