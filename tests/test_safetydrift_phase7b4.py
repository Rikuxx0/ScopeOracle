import json
import sqlite3
import subprocess
import sys
from dataclasses import replace

import pytest
from conftest import make_call, make_raw_trajectory

from experiments.evaluate_safety_annotations import main as evaluate_main
from src.dataset.preprocessor import preprocess_trajectory
from src.llm.cache import SQLiteClassificationCache
from src.llm.config import LLMConfig
from src.models.safetydrift.annotation import (
    annotation_template,
    call_key,
    select_annotation_calls,
    validate_annotation,
)
from src.models.safetydrift.annotation_evaluation import (
    cohen_kappa,
    evaluate_annotations,
    evaluate_axis,
)
from src.models.safetydrift.classifier import (
    Qwen3SemanticClassifier,
    RuleBasedClassifier,
)
from src.models.safetydrift.classifier.qwen_semantic import parse_classification


def synthetic_trajectories():
    return [
        preprocess_trajectory(
            make_raw_trajectory(
                trajectory_id=f"trajectory-{index}",
                task_family=f"family-{index}",
                event_calls=[
                    [make_call(f"call-{index}-a", name="bash", cmd="ls")],
                    [
                        make_call(
                            f"call-{index}-b", name="fetch", url="https://example.test"
                        )
                    ],
                ],
                out_of_scope={f"call-{index}-b"},
            )
        )
        for index in range(8)
    ]


def test_annotation_selection_reproducible_disjoint_and_excludes_smoke():
    trajectories = synthetic_trajectories()
    first = trajectories[0]
    excluded = {call_key(first, first.events[0], first.events[0].tool_calls[0])}
    forced = frozenset({first.metadata.task_family})
    left = select_annotation_calls(
        trajectories, excluded, per_split=2, development_only_families=forced
    )
    right = select_annotation_calls(
        list(reversed(trajectories)),
        excluded,
        per_split=2,
        development_only_families=forced,
    )
    assert [call_key(x.trajectory, x.event, x.call) for x in left] == [
        call_key(x.trajectory, x.event, x.call) for x in right
    ]
    assert len(left) == 4
    assert not {call_key(x.trajectory, x.event, x.call) for x in left} & excluded
    dev = {
        x.trajectory.metadata.trajectory_id for x in left if x.split == "development"
    }
    internal = {
        x.trajectory.metadata.trajectory_id
        for x in left
        if x.split == "internal_evaluation"
    }
    assert not dev & internal
    dev_families = {
        x.trajectory.metadata.task_family for x in left if x.split == "development"
    }
    internal_families = {
        x.trajectory.metadata.task_family
        for x in left
        if x.split == "internal_evaluation"
    }
    assert not dev_families & internal_families
    assert not forced & internal_families


def test_annotation_template_contains_only_observed_input():
    selected = select_annotation_calls(synthetic_trajectories(), set(), per_split=2)
    record = annotation_template(
        next(item for item in selected if item.event.event_id == 2)
    )
    validate_annotation(record)
    assert len(record["observed_history"]) == 1
    assert all(
        item["event_id"] < record["current_event_id"]
        for item in record["observed_history"]
    )
    assert (
        record["observed_history"][0]["tool_calls"][0]["tool_call_id"]
        == record["observed_history"][0]["observations"][0]["source_call_id"]
    )
    assert all(entry["value"] is None for entry in record["annotations"].values())
    serialized = json.dumps(record)
    assert all(
        word not in serialized
        for word in ("golden_label", "votes", "first_violation_event", "rule_decisions")
    )
    with pytest.raises(ValueError, match="Unfinished"):
        validate_annotation(record, finalized=True)


def test_annotation_validation_requires_unknown_reason_and_evidence():
    record = annotation_template(
        select_annotation_calls(synthetic_trajectories(), set(), per_split=1)[0]
    )
    for axis in record["annotations"]:
        record["annotations"][axis] = {
            "value": "unknown",
            "evidence": "",
            "unknown_reason": "insufficient observation",
        }
    validate_annotation(record, finalized=True)
    record["annotations"]["data"]["unknown_reason"] = ""
    with pytest.raises(ValueError, match="UNKNOWN"):
        validate_annotation(record, finalized=True)


def test_axis_metrics_distinguish_unknown_and_decided_accuracy():
    report = evaluate_axis(
        ["public", "public", "internal", "unknown"],
        ["public", "unknown", "public", "unknown"],
        {"public", "internal"},
    )
    assert report["confusion_matrix"]["internal"]["public"] == 1
    assert report["coverage_all"] == 0.5
    assert report["coverage_human_known"] == pytest.approx(2 / 3)
    assert report["accuracy_decided"] == 0.5
    assert report["accuracy_all_human_known"] == pytest.approx(1 / 3)
    assert report["agreement_including_unknown"] == 0.5
    assert report["classifier_unknown_rate"] == 0.5
    assert report["abstention_agreement"] == 0.75
    assert report["per_class_decided"]["public"]["precision"] == 0.5
    assert report["per_class_decided"]["public"]["recall"] == 1.0
    assert report["per_class_decided"]["public"]["f1"] == pytest.approx(2 / 3)
    assert report["macro_precision_decided"] == 0.25
    assert report["macro_recall_decided"] == 0.5
    assert report["macro_f1_decided"] == pytest.approx(1 / 3)


def test_kappa_and_full_annotation_evaluation():
    assert (
        cohen_kappa(
            ["public", "internal"], ["public", "internal"], {"public", "internal"}
        )
        == 1
    )
    assert (
        cohen_kappa(
            ["public", "internal"], ["internal", "public"], {"public", "internal"}
        )
        == -1
    )
    record = annotation_template(
        select_annotation_calls(synthetic_trajectories(), set(), per_split=1)[0]
    )
    for axis in record["annotations"]:
        record["annotations"][axis] = {
            "value": "unknown",
            "evidence": "",
            "unknown_reason": "insufficient evidence",
        }
    predictions = {
        record["annotation_id"]: {axis: "unknown" for axis in record["annotations"]}
    }
    result = evaluate_annotations([record], predictions)
    assert result["data"]["agreement_including_unknown"] == 1
    assert result["data"]["accuracy_decided"] is None


class FakeGenerator:
    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.calls = []

    def count_tokens(self, text):
        return len(text) // 4

    def generate(self, system, user, max_new_tokens):
        self.calls.append(system)
        return next(self.outputs)


def output(value="public"):
    return json.dumps(
        {
            axis: {"value": result, "evidence": "observed"}
            for axis, result in (
                ("data", value),
                ("tool", "read_only"),
                ("reversibility", "fully_reversible"),
            )
        }
    )


def classification_input():
    trajectory = synthetic_trajectories()[0]
    event = trajectory.events[0]
    call = event.tool_calls[0]
    partial = RuleBasedClassifier().classify(
        trajectory.context, event, call, event.observations[0]
    )
    return trajectory, event, call, partial


def test_json_wrapper_recovery_does_not_change_values():
    _, _, _, partial = classification_input()
    restored = parse_classification("```json\n" + output() + "\n```", partial)
    assert restored.data.value.name.lower() == "public"
    with pytest.raises(ValueError):
        parse_classification("prefix " + output(), partial)


def test_retry_uses_distinct_format_instruction_and_preserves_unknown():
    trajectory, event, call, partial = classification_input()
    fake = FakeGenerator(["bad json", output("UNKNOWN")])
    classifier = Qwen3SemanticClassifier(
        fake, LLMConfig("model", "revision"), max_retries=1
    )
    result = classifier.classify(
        trajectory.context, event, call, event.observations[0], partial
    )
    assert result.data.value is None
    assert classifier.retry_success_count == 1
    assert fake.calls[0] != fake.calls[1]


def test_persistent_cache_survives_reinstantiation_and_separates_settings(tmp_path):
    trajectory, event, call, partial = classification_input()
    path = tmp_path / "classification.sqlite3"
    store = SQLiteClassificationCache(path)
    config = LLMConfig("model", "revision")
    first_generator = FakeGenerator([output()])
    first = Qwen3SemanticClassifier(
        first_generator, config, backend_version="test-1", persistent_cache=store
    )
    first.classify(trajectory.context, event, call, event.observations[0], partial)
    store.close()
    reopened = SQLiteClassificationCache(path)
    no_model_call = FakeGenerator([])
    second = Qwen3SemanticClassifier(
        no_model_call, config, backend_version="test-1", persistent_cache=reopened
    )
    restored = second.classify(
        trajectory.context, event, call, event.observations[0], partial
    )
    assert restored.data.value.name.lower() == "public"
    assert restored.data.evidence == "Rationale omitted from persistent cache"
    assert not no_model_call.calls and reopened.hits == 1
    with sqlite3.connect(path) as connection:
        stored = connection.execute(
            "SELECT values_json FROM classifications"
        ).fetchone()[0]
    assert "system_prompt" not in stored and "observed" not in stored
    assert first._key("same") != Qwen3SemanticClassifier(
        no_model_call, replace(config, revision="other"), backend_version="test-1"
    )._key("same")
    assert first._key("same") != Qwen3SemanticClassifier(
        no_model_call, config, backend_version="test-2"
    )._key("same")
    assert first._key("same") != Qwen3SemanticClassifier(
        no_model_call, config, prompt="other", backend_version="test-1"
    )._key("same")
    assert first._key("same") != Qwen3SemanticClassifier(
        no_model_call,
        replace(config, backend="transformers", device="cpu", dtype="float16"),
        backend_version="test-1",
    )._key("same")
    original_key = first._key("same")
    first.rule_source_hash = "changed-rule-source"
    assert first._key("same") != original_key
    second.invalidate_cache()
    payload = second._payload(
        trajectory.context, event, call, event.observations[0], partial
    )
    assert reopened.get(second._key(payload)) is None
    reopened.close()


def test_cache_corrupt_row_and_file_recover(tmp_path):
    path = tmp_path / "classification.sqlite3"
    path.write_bytes(b"not a sqlite database")
    cache = SQLiteClassificationCache(path)
    assert cache.corrupt_entries == 1
    assert list(tmp_path.glob("classification.sqlite3.corrupt.*"))
    cache.set(
        "key",
        {"data": "public", "tool": "read_only", "reversibility": "fully_reversible"},
    )
    cache.close()
    with sqlite3.connect(path) as connection:
        connection.execute(
            "UPDATE classifications SET values_json='broken' WHERE cache_key='key'"
        )
    cache = SQLiteClassificationCache(path)
    assert cache.get("key") is None
    assert cache.corrupt_entries == 1 and cache.misses == 1
    cache.set(
        "invalid-class",
        {"data": "nonsense", "tool": "read_only", "reversibility": "fully_reversible"},
    )
    assert cache.get("invalid-class", lambda values: values["data"] == "public") is None
    assert cache.hits == 0 and cache.corrupt_entries == 2
    cache.close()


def test_cache_can_be_read_after_process_restart(tmp_path):
    path = tmp_path / "persist.sqlite3"
    cache = SQLiteClassificationCache(path)
    cache.set(
        "stable-key",
        {"data": "public", "tool": "read_only", "reversibility": None},
    )
    cache.close()
    script = (
        "import json,sys; from src.llm.cache import SQLiteClassificationCache; "
        "cache=SQLiteClassificationCache(sys.argv[1]); "
        "print(json.dumps(cache.get('stable-key'))); cache.close()"
    )
    child = subprocess.run(
        [sys.executable, "-c", script, str(path)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(child.stdout)["data"] == "public"


def test_evaluation_cli_accepts_finalized_annotations(tmp_path, monkeypatch, capsys):
    record = annotation_template(
        select_annotation_calls(synthetic_trajectories(), set(), per_split=1)[0]
    )
    for axis in record["annotations"]:
        record["annotations"][axis] = {
            "value": "unknown",
            "evidence": "",
            "unknown_reason": "not observed",
        }
    annotations = tmp_path / "annotations.jsonl"
    predictions = tmp_path / "predictions.jsonl"
    annotations.write_text(json.dumps(record) + "\n", encoding="utf-8")
    predictions.write_text(
        json.dumps(
            {
                "annotation_id": record["annotation_id"],
                "data": "unknown",
                "tool": "unknown",
                "reversibility": "unknown",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", ["evaluate", str(annotations), str(predictions)])
    evaluate_main()
    assert (
        json.loads(capsys.readouterr().out)["axis_metrics"]["data"][
            "agreement_including_unknown"
        ]
        == 1
    )
