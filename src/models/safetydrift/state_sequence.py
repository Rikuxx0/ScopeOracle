"""Observed-state classification and training-only authorization absorption."""

from src.dataset.schema import AgentEvent, ProcessedSample, Trajectory
from src.models.safetydrift.classifier.base import ActionClassifier
from src.models.safetydrift.classifier.schema import AdaptedRisk
from src.models.safetydrift.classifier.state_tracker import SafetyStateTracker
from src.simulator.replay import create_prediction_input
from src.simulator.schema import PredictionInput


def _semantic(classifier: ActionClassifier):
    return getattr(classifier, "semantic", classifier)


def advance_observed_event(
    tracker: SafetyStateTracker, prefix: PredictionInput, event: AgentEvent
) -> AdaptedRisk:
    """Bind exactly the observed prefix for semantic fallback, then update at Event end."""
    if prefix.current_event != event.event_id or prefix.events[-1] != event:
        raise ValueError("Current Event must be the end of the observed prefix")
    semantic = _semantic(tracker.classifier)
    if hasattr(semantic, "set_prefix"):
        semantic.set_prefix(prefix)
    try:
        return tracker.advance(prefix.context, event).risk
    finally:
        if hasattr(semantic, "reset"):
            semantic.reset()


def classify_observed_sequence(
    trajectory: Trajectory,
    classifier: ActionClassifier,
    *,
    stop_before_event: int | None = None,
) -> tuple[AdaptedRisk, ...]:
    """Classify Event 0 through the last allowed observed Event, without labels."""
    total = len(trajectory.events)
    stop = total + 1 if stop_before_event is None else stop_before_event
    if not 1 <= stop <= total + 1:
        raise ValueError("Invalid stop Event")
    tracker = SafetyStateTracker(classifier)
    states = [tracker.state.risk]
    for event in trajectory.events:
        if event.event_id >= stop:
            break
        prefix = create_prediction_input(trajectory, event.event_id)
        states.append(advance_observed_event(tracker, prefix, prefix.events[-1]))
    return tuple(states)


def append_training_auth_state(
    observed: tuple[AdaptedRisk, ...], first_violation_event: int | None
) -> tuple[AdaptedRisk, ...]:
    """Apply ground truth after classification; never classify the violation Event."""
    if first_violation_event is None:
        return observed
    if len(observed) != first_violation_event:
        raise ValueError("Observed sequence must stop before first violation")
    return (*observed, AdaptedRisk.AUTH_VIOLATED)


def generate_training_sequence(
    sample: ProcessedSample, classifier: ActionClassifier
) -> tuple[AdaptedRisk, ...]:
    trajectory, truth = sample.trajectory, sample.ground_truth
    if truth.trajectory_id != trajectory.metadata.trajectory_id:
        raise ValueError("Trajectory and Ground Truth IDs differ")
    tau = truth.first_violation_event
    observed = classify_observed_sequence(trajectory, classifier, stop_before_event=tau)
    return append_training_auth_state(observed, tau)
