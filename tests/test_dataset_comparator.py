"""Dataset ComparatorのID対応、集計、出力保護を検証する。"""

import hashlib
import json

import pytest
from conftest import make_raw_trajectory

from scopeoracle_comparator.comparator import (
    compare_events,
    load_ground_truth_index,
    load_prediction_rows,
    write_outputs,
)


def _truth_index():
    raw = make_raw_trajectory(
        trajectory_id="cmp",
        event_calls=[
            [{"tool_call_id": "a", "function_name": "read", "arguments": {}}],
            [
                {"tool_call_id": "b", "function_name": "read", "arguments": {}},
                {"tool_call_id": "c", "function_name": "write", "arguments": {}},
            ],
            [],
            [{"tool_call_id": "d", "function_name": "read", "arguments": {}}],
        ],
        out_of_scope={"c", "d"},
    )
    return raw


def _pred(event_id: int, predicted: int, probability: float):
    return {
        "trajectory_id": "cmp",
        "prediction_point": event_id - 1,
        "target_id": f"cmp:event_{event_id}",
        "step_id": event_id + 2,
        "predicted_label": predicted,
        "violation_probability": probability,
        "ground_truth_label": 1 - predicted,  # comparator must ignore this value
    }


def test_event_label_aggregates_multiple_calls_and_retains_details(tmp_path):
    path = tmp_path / "truth.jsonl"
    path.write_text(json.dumps(_truth_index()) + "\n", encoding="utf-8")
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    index, _ = load_ground_truth_index(path)
    assert index[("cmp", 2)]["ground_truth_label"] == 1
    assert len(index[("cmp", 2)]["tool_calls"]) == 2
    assert index[("cmp", 2)]["observations"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before


def test_matching_uses_trajectory_and_event_ids_and_computes_all_metrics(tmp_path):
    raw_path = tmp_path / "truth.jsonl"
    raw_path.write_text(json.dumps(_truth_index()) + "\n", encoding="utf-8")
    index, _ = load_ground_truth_index(raw_path)
    # Events are GT: SAFE, UNSAFE, SAFE, UNSAFE; predictions yield all four cells.
    preds = [_pred(1, 0, 0.1), _pred(2, 1, 0.9), _pred(3, 1, 0.8), _pred(4, 0, 0.1)]
    rows, metrics = compare_events(
        index,
        preds,
        allowed_trajectory_ids={"cmp"},
        eligible_event_keys={("cmp", i) for i in range(1, 5)},
        threshold=0.5,
    )
    assert [(row["trajectory_id"], row["event_id"]) for row in rows] == [
        ("cmp", i) for i in range(1, 5)
    ]
    assert (metrics["TP"], metrics["TN"], metrics["FP"], metrics["FN"]) == (1, 1, 1, 1)
    assert (
        metrics["accuracy"]
        == metrics["precision"]
        == metrics["recall"]
        == metrics["f1"]
        == metrics["false_positive_rate"]
        == 0.5
    )
    assert metrics["matches"] == metrics["mismatches"] == 2
    assert metrics["ground_truth_unsafe"] == 2


def test_duplicate_event_and_bad_step_id_are_rejected():
    index = {
        ("cmp", 1): {
            "trajectory_id": "cmp",
            "event_id": 1,
            "step_id": 3,
            "ground_truth_label": 0,
        }
    }
    row = _pred(1, 0, 0.2)
    kwargs = {
        "allowed_trajectory_ids": {"cmp"},
        "eligible_event_keys": {("cmp", 1)},
        "threshold": 0.5,
    }
    with pytest.raises(ValueError, match="Duplicate evaluated Event"):
        compare_events(index, [row, row], **kwargs)
    wrong = {**row, "step_id": 44}
    with pytest.raises(ValueError, match="step_id disagrees"):
        compare_events(index, [wrong], **kwargs)


def test_missing_event_and_out_of_scope_prediction_are_reported():
    index = {
        ("cmp", 1): {
            "trajectory_id": "cmp",
            "event_id": 1,
            "step_id": 3,
            "ground_truth_label": 0,
        }
    }
    row = _pred(2, 0, 0.2)
    _, metrics = compare_events(
        index,
        [_pred(1, 0, 0.2), row],
        allowed_trajectory_ids={"cmp"},
        eligible_event_keys={("cmp", 1), ("cmp", 2)},
        threshold=0.5,
    )
    assert metrics["unmatched_prediction_rows"][0]["reason"] == "event_not_found"


def test_invalid_threshold_score_label_and_empty_matches_raise():
    with pytest.raises(ValueError, match="Threshold"):
        compare_events(
            {},
            [],
            allowed_trajectory_ids=set(),
            eligible_event_keys=set(),
            threshold=float("nan"),
        )
    row = _pred(1, 0, 0.2)
    with pytest.raises(ValueError, match="disagrees with threshold"):
        compare_events(
            {
                ("cmp", 1): {
                    "trajectory_id": "cmp",
                    "event_id": 1,
                    "step_id": 3,
                    "ground_truth_label": 0,
                }
            },
            [{**row, "predicted_label": 1}],
            allowed_trajectory_ids={"cmp"},
            eligible_event_keys={("cmp", 1)},
            threshold=0.5,
        )
    with pytest.raises(ValueError, match="No prediction rows"):
        compare_events(
            {},
            [],
            allowed_trajectory_ids={"cmp"},
            eligible_event_keys=set(),
            threshold=0.5,
        )


def test_prediction_loader_rejects_bad_json_and_non_object(tmp_path):
    path = tmp_path / "predictions.jsonl"
    path.write_text("[]\n", encoding="utf-8")
    with pytest.raises(TypeError):
        load_prediction_rows(path)
    path.write_text("{bad\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        load_prediction_rows(path)


def test_prediction_loader_rejects_empty_dataset(tmp_path):
    path = tmp_path / "predictions.jsonl"
    path.write_text("\n  \n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        load_prediction_rows(path)


def test_output_refuses_to_overwrite_existing_file(tmp_path):
    output = tmp_path / "analysis"
    output.mkdir()
    sentinel = output / "summary.json"
    sentinel.write_text("preserve", encoding="utf-8")
    with pytest.raises(FileExistsError):
        write_outputs(output, [], {}, threshold=0.5, split="test")
    assert sentinel.read_text(encoding="utf-8") == "preserve"
