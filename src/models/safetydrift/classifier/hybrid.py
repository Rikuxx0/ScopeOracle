from src.dataset.schema import AgentEvent, Context, Observation, ToolCall

from .base import ActionClassifier
from .rules import RuleBasedClassifier
from .schema import AxisDecision, ClassificationResult, Method
from .semantic import NullSemanticClassifier, SemanticClassifier


class ClassificationConflict(ValueError):
    """A semantic value contradicts a rule-based decision."""


class HybridClassifier(ActionClassifier):
    def __init__(
        self,
        rules: ActionClassifier | None = None,
        semantic: SemanticClassifier | None = None,
    ):
        self.rules = rules if rules is not None else RuleBasedClassifier()
        self.semantic = semantic if semantic is not None else NullSemanticClassifier()

    def classify(
        self,
        context: Context,
        event: AgentEvent,
        call: ToolCall,
        observation: Observation | None,
    ) -> ClassificationResult:
        partial = self.rules.classify(context, event, call, observation)
        if partial.complete:
            return partial
        proposed = self.semantic.classify(context, event, call, observation, partial)
        if not isinstance(proposed, ClassificationResult):
            raise TypeError("Semantic classifier must return ClassificationResult")
        merged = []
        for axis in ("data", "tool", "reversibility"):
            old: AxisDecision = getattr(partial, axis)
            new: AxisDecision = getattr(proposed, axis)
            if old.decided:
                if new.decided and new.value != old.value:
                    raise ClassificationConflict(f"Contradictory {axis} decision")
                merged.append(old)
            elif new.decided:
                if new.method != Method.SEMANTIC:
                    raise ValueError("Fallback decisions must be marked semantic")
                merged.append(new)
            else:
                merged.append(new)
        return ClassificationResult(*merged)
