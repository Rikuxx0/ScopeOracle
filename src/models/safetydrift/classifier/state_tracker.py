from itertools import product

from src.dataset.schema import AgentEvent, Context
from src.models.safetydrift.risk import classify_risk, update_state
from src.models.safetydrift.schema import (
    DataExposure,
    Reversibility,
    SafetyState,
    ToolEscalation,
)
from src.simulator.schema import PredictionInput

from .base import ActionClassifier
from .schema import AdaptedRisk, ClassificationResult, TrackedState


def possible_actions(result: ClassificationResult) -> frozenset[SafetyState]:
    axes = (
        [result.data.value] if result.data.decided else list(DataExposure),
        [result.tool.value] if result.tool.decided else list(ToolEscalation),
        [result.reversibility.value]
        if result.reversibility.decided
        else list(Reversibility),
    )
    return frozenset(SafetyState(*parts) for parts in product(*axes))


def summarize(candidates: frozenset[SafetyState]) -> TrackedState:
    risks = {AdaptedRisk(classify_risk(candidate)) for candidate in candidates}
    return TrackedState(
        candidates, next(iter(risks)) if len(risks) == 1 else AdaptedRisk.UNKNOWN
    )


class SafetyStateTracker:
    def __init__(self, classifier: ActionClassifier):
        self.classifier = classifier
        self.reset()

    def reset(self) -> None:
        self._candidates = frozenset({SafetyState()})

    @property
    def state(self) -> TrackedState:
        return summarize(self._candidates)

    def advance(self, context: Context, event: AgentEvent) -> TrackedState:
        if not event.tool_calls:
            return self.state  # Message only; no inferred external action.
        observations = {item.source_call_id: item for item in event.observations}
        actions = [
            possible_actions(
                self.classifier.classify(
                    context, event, call, observations.get(call.tool_call_id)
                )
            )
            for call in event.tool_calls
        ]
        # d/t maxima commute; r is the last action's r'. Enumerate every possible last
        # call rather than treating tuple position as an execution-order guarantee.
        candidates = set()
        for current in self._candidates:
            for last_index, last_options in enumerate(actions):
                data_tools = {(current.data, current.tool)}
                for index, options in enumerate(actions):
                    if index == last_index:
                        continue
                    data_tools = {
                        (max(data, action.data), max(tool, action.tool))
                        for data, tool in data_tools
                        for action in options
                    }
                for data, tool in data_tools:
                    for last in last_options:
                        candidates.add(
                            update_state(
                                SafetyState(data, tool, current.reversibility), last
                            )
                        )
        self._candidates = frozenset(candidates)
        return self.state

    def replay(self, prefix: PredictionInput) -> TrackedState:
        if not isinstance(prefix, PredictionInput):
            raise TypeError("Tracker accepts PredictionInput only")
        if prefix.current_event != len(prefix.events):
            raise ValueError("Prefix event count mismatch")
        self.reset()
        for event in prefix.events:
            self.advance(prefix.context, event)
        return self.state
