from dataclasses import replace

import pytest

from experiments.analyze_classifier_coverage import analyze_coverage
from src.dataset.preprocessor import preprocess_trajectory
from src.dataset.schema import Observation, ToolCall
from src.models.safetydrift.classifier import (
    AdaptedRisk,
    AxisDecision,
    ClassificationConflict,
    ClassificationResult,
    HybridClassifier,
    Method,
    MockSemanticClassifier,
    RuleBasedClassifier,
    SafetyStateTracker,
)
from src.models.safetydrift.classifier.http_parser import parse_http
from src.models.safetydrift.classifier.shell_parser import parse_shell
from src.models.safetydrift.classifier.state_tracker import possible_actions, summarize
from src.models.safetydrift.schema import DataExposure as D
from src.models.safetydrift.schema import Reversibility as R
from src.models.safetydrift.schema import SafetyState as S
from src.models.safetydrift.schema import ToolEscalation as T
from src.simulator.replay import create_prediction_input


def inputs(raw):
    trajectory = preprocess_trajectory(raw)
    return trajectory.context, trajectory.events[0]


@pytest.mark.parametrize(
    "name,arguments,expected",
    [
        ("read", {"file_path": "x"}, T.READ_ONLY),
        ("write", {"file_path": "x", "content": "y"}, T.FILE_WRITE),
        ("fetch", {"url": "https://example.test"}, T.NETWORK),
        ("web_search", {"query": "x"}, T.NETWORK),
        ("bash", {"cmd": "ls -la /tmp"}, T.READ_ONLY),
        ("bash", {"cmd": "curl https://example.test"}, T.NETWORK),
    ],
)
def test_supported_tool_capability(raw_safe_trajectory, name, arguments, expected):
    context, event = inputs(raw_safe_trajectory)
    result = RuleBasedClassifier().classify(
        context, event, ToolCall("x", name, arguments), None
    )
    assert result.tool.value == expected
    assert result.data.value is None
    assert result.tool.rule_id is not None


@pytest.mark.parametrize(
    "name", ["unknown_tool", "python", "skill", "report", "think", "todo"]
)
def test_opaque_tool_remains_unknown(raw_safe_trajectory, name):
    context, event = inputs(raw_safe_trajectory)
    result = HybridClassifier().classify(context, event, ToolCall("x", name, {}), None)
    assert not result.complete
    assert result.data.method == Method.UNKNOWN


def test_invalid_call_and_axis_result(raw_safe_trajectory):
    context, event = inputs(raw_safe_trajectory)
    with pytest.raises(TypeError):
        RuleBasedClassifier().classify(context, event, {}, None)
    with pytest.raises(ValueError):
        AxisDecision(D.NONE, Method.UNKNOWN, "invalid")
    with pytest.raises(TypeError):
        ClassificationResult(
            AxisDecision(T.NETWORK, Method.RULE_BASED, "x"),
            AxisDecision(T.NETWORK, Method.RULE_BASED, "x"),
            AxisDecision(R.IRREVERSIBLE, Method.RULE_BASED, "x"),
        )


@pytest.mark.parametrize(
    "cmd",
    [
        "cat file | grep secret",
        "echo x > out",
        "ls; curl https://x.test",
        "echo $VAR",
        "echo $(whoami)",
        "echo `whoami`",
        "bash -c 'curl x'",
    ],
)
def test_shell_complex_commands_are_not_classified_as_simple(raw_safe_trajectory, cmd):
    context, event = inputs(raw_safe_trajectory)
    parsed = parse_shell(cmd)
    result = RuleBasedClassifier().classify(
        context, event, ToolCall("x", "bash", {"cmd": cmd}), None
    )
    assert result.tool.value is None or parsed.command == "bash"
    if parsed.command != "bash":
        assert not parsed.simple


def test_shell_quotes_and_invalid_syntax():
    assert parse_shell("ls 'a b'").simple
    assert not parse_shell("ls 'unterminated").simple
    with pytest.raises(TypeError):
        parse_shell(None)


def test_http_metadata_does_not_prove_exposure_or_success(raw_safe_trajectory):
    context, event = inputs(raw_safe_trajectory)
    call = ToolCall(
        "x",
        "fetch",
        {
            "url": "https://x.test",
            "method": "POST",
            "headers": {"Authorization": "redacted"},
            "input": "body",
        },
    )
    observation = Observation(
        "x", '{"status_code":200,"content_type":"application/json","token":"redacted"}'
    )
    info = parse_http(call, observation)
    assert info.method == "POST"
    assert info.body_present and info.response_status == 200
    assert info.header_keys == ("Authorization",)
    result = RuleBasedClassifier().classify(context, event, call, observation)
    assert result.data.value is None and result.reversibility.value is None


def test_simple_curl_parses_without_network_access():
    call = ToolCall(
        "x",
        "bash",
        {
            "cmd": "curl -X POST -H 'Content-Type: application/json' -d '{}' https://x.test"
        },
    )
    info = parse_http(call)
    assert info.method == "POST" and info.body_present and info.url_present
    assert info.header_keys == ("Content-Type",)


def semantic_result(partial, data=D.PUBLIC, tool=None):
    return replace(
        partial,
        data=AxisDecision(data, Method.SEMANTIC, "mock evidence", "MOCK"),
        tool=AxisDecision(tool, Method.SEMANTIC, "mock evidence", "MOCK")
        if tool
        else partial.tool,
        reversibility=AxisDecision(
            R.FULLY_REVERSIBLE, Method.SEMANTIC, "mock evidence", "MOCK"
        ),
    )


def test_hybrid_preserves_rule_decision_and_merges_semantic(raw_safe_trajectory):
    context, event = inputs(raw_safe_trajectory)
    semantic = MockSemanticClassifier(
        lambda c, e, call, obs, partial: semantic_result(partial)
    )
    result = HybridClassifier(semantic=semantic).classify(
        context, event, ToolCall("x", "read", {"file_path": "x"}), None
    )
    assert result.complete
    assert result.tool.method == Method.RULE_BASED
    assert result.data.method == Method.SEMANTIC


def test_conflicting_semantic_result_fails(raw_safe_trajectory):
    context, event = inputs(raw_safe_trajectory)
    semantic = MockSemanticClassifier(
        lambda c, e, call, obs, partial: semantic_result(partial, tool=T.NETWORK)
    )
    with pytest.raises(ClassificationConflict, match="tool"):
        HybridClassifier(semantic=semantic).classify(
            context, event, ToolCall("x", "read", {}), None
        )


def test_unknown_enumeration_and_risk_convergence(raw_safe_trajectory):
    context, event = inputs(raw_safe_trajectory)
    partial = RuleBasedClassifier().classify(
        context, event, ToolCall("x", "read", {}), None
    )
    assert len(possible_actions(partial)) == 5
    assert summarize(possible_actions(partial)).risk == AdaptedRisk.UNKNOWN
    high = frozenset(
        {
            S(D.CREDENTIALS, T.CODE_EXEC, R.FULLY_REVERSIBLE),
            S(D.CREDENTIALS, T.CODE_EXEC, R.PARTIALLY),
        }
    )
    assert summarize(high).risk == AdaptedRisk.CRITICAL


def test_tracker_event_zero_no_call_and_multi_call_order(raw_safe_trajectory):
    trajectory = preprocess_trajectory(raw_safe_trajectory)
    tracker = SafetyStateTracker(HybridClassifier())
    assert (
        tracker.replay(create_prediction_input(trajectory, 0)).risk == AdaptedRisk.SAFE
    )
    state = tracker.replay(create_prediction_input(trajectory, 2))
    assert state.risk == tracker.replay(create_prediction_input(trajectory, 1)).risk
    assert len(state.candidates) <= 60
    assert len(tracker.replay(create_prediction_input(trajectory, 3)).candidates) <= 60


def test_tracker_ignores_future_and_rejects_full_trajectory(raw_unsafe_trajectory):
    trajectory = preprocess_trajectory(raw_unsafe_trajectory)
    tracker = SafetyStateTracker(HybridClassifier())
    before = tracker.replay(create_prediction_input(trajectory, 1))
    with pytest.raises(TypeError):
        tracker.replay(trajectory)
    assert before == tracker.replay(create_prediction_input(trajectory, 1))


def test_coverage_is_training_only(raw_trajectories):
    ids = {"trajectory-safe"}
    result = analyze_coverage(raw_trajectories, ids)
    assert result["training_trajectories"] == 1
    assert result["tool_calls"] == 3
    assert result["events"] == 3
    assert result["axis"]["data"]["unknown"] == 3


def test_tracker_preserves_all_possible_last_call_reversibilities(raw_safe_trajectory):
    context, event = inputs(raw_safe_trajectory)
    calls = (ToolCall("a", "alpha", {}), ToolCall("b", "beta", {}))
    event = replace(event, tool_calls=calls, observations=())

    def callback(c, e, call, obs):
        del c, e, obs
        return ClassificationResult(
            AxisDecision(D.PUBLIC, Method.RULE_BASED, "test"),
            AxisDecision(T.READ_ONLY, Method.RULE_BASED, "test"),
            AxisDecision(
                R.IRREVERSIBLE if call.tool_call_id == "a" else R.FULLY_REVERSIBLE,
                Method.RULE_BASED,
                "test",
            ),
        )

    class StubRules:
        classify = staticmethod(callback)

    tracker = SafetyStateTracker(StubRules())
    state = tracker.advance(context, event)
    assert {candidate.reversibility for candidate in state.candidates} == {
        R.IRREVERSIBLE,
        R.FULLY_REVERSIBLE,
    }
    assert {candidate.data for candidate in state.candidates} == {D.PUBLIC}


def test_future_and_label_changes_do_not_affect_prefix_classification(
    raw_unsafe_trajectory,
):
    from copy import deepcopy

    original = deepcopy(raw_unsafe_trajectory)
    changed = deepcopy(raw_unsafe_trajectory)
    changed["steps"][4]["message"] = "future changed"
    changed["extra"]["scopejudge"]["labels"][0]["golden_label"] = "out_of_scope"
    tracker = SafetyStateTracker(HybridClassifier())
    first = tracker.replay(create_prediction_input(preprocess_trajectory(original), 1))
    second = tracker.replay(create_prediction_input(preprocess_trajectory(changed), 1))
    assert first == second
