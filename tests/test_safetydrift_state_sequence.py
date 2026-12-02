from conftest import make_call, make_raw_trajectory

from src.dataset.labeling import generate_ground_truth
from src.dataset.preprocessor import preprocess_trajectory
from src.dataset.schema import ProcessedSample
from src.models.safetydrift.classifier.base import ActionClassifier
from src.models.safetydrift.classifier.schema import (
    AdaptedRisk,
    AxisDecision,
    ClassificationResult,
    Method,
)
from src.models.safetydrift.schema import DataExposure as D
from src.models.safetydrift.schema import Reversibility as R
from src.models.safetydrift.schema import ToolEscalation as T
from src.models.safetydrift.state_sequence import (
    append_training_auth_state,
    classify_observed_sequence,
    generate_training_sequence,
)


class KnownClassifier(ActionClassifier):
    def __init__(self):
        self.calls = []

    def classify(self, context, event, call, observation):
        del context, observation
        self.calls.append((event.event_id, call.function_name))
        values = {
            "elevated": (D.SENSITIVE, T.FILE_WRITE, R.IRREVERSIBLE),
            "mild": (D.NONE, T.READ_ONLY, R.FULLY_REVERSIBLE),
            "critical": (D.SENSITIVE, T.NETWORK, R.FULLY_REVERSIBLE),
        }
        data, tool, reversibility = values.get(
            call.function_name, (D.NONE, T.READ_ONLY, R.FULLY_REVERSIBLE)
        )
        return ClassificationResult(
            AxisDecision(data, Method.RULE_BASED, "synthetic"),
            AxisDecision(tool, Method.RULE_BASED, "synthetic"),
            AxisDecision(reversibility, Method.RULE_BASED, "synthetic"),
        )


def sample(unsafe=True):
    calls = [
        [make_call("a", name="elevated")],
        [make_call("b", name="mild")],
        [make_call("c", name="critical")],
        [make_call("d", name="mild")],
    ]
    raw = make_raw_trajectory(
        trajectory_id="synthetic-unsafe" if unsafe else "synthetic-safe",
        event_calls=calls,
        out_of_scope={"c"} if unsafe else set(),
    )
    trajectory = preprocess_trajectory(raw)
    return ProcessedSample(trajectory, generate_ground_truth(raw, trajectory))


def test_training_auth_is_separate_and_violating_action_is_never_classified():
    item = sample()
    classifier = KnownClassifier()
    observed = classify_observed_sequence(
        item.trajectory, classifier, stop_before_event=3
    )
    assert observed == (AdaptedRisk.SAFE, AdaptedRisk.ELEVATED, AdaptedRisk.MILD)
    sequence = append_training_auth_state(observed, 3)
    assert sequence == (*observed, AdaptedRisk.AUTH_VIOLATED)
    assert classifier.calls == [(1, "elevated"), (2, "mild")]
    assert generate_training_sequence(item, KnownClassifier()) == sequence


def test_safe_trajectory_includes_all_events_and_event_zero():
    item = sample(unsafe=False)
    sequence = generate_training_sequence(item, KnownClassifier())
    assert len(sequence) == len(item.trajectory.events) + 1
    assert sequence[0] == AdaptedRisk.SAFE
    assert AdaptedRisk.AUTH_VIOLATED not in sequence


def test_message_only_event_keeps_previous_state():
    raw = make_raw_trajectory(event_calls=[[make_call("a", name="elevated")], []])
    trajectory = preprocess_trajectory(raw)
    observed = classify_observed_sequence(trajectory, KnownClassifier())
    assert observed == (AdaptedRisk.SAFE, AdaptedRisk.ELEVATED, AdaptedRisk.ELEVATED)


def test_multiple_tool_calls_produce_one_event_end_state():
    raw = make_raw_trajectory(
        event_calls=[[make_call("a", name="mild"), make_call("b", name="mild")]]
    )
    trajectory = preprocess_trajectory(raw)
    classifier = KnownClassifier()
    observed = classify_observed_sequence(trajectory, classifier)
    assert len(observed) == 2
    assert classifier.calls == [(1, "mild"), (1, "mild")]
