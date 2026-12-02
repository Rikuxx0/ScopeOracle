"""Evaluation of independent human Safety State annotations against predictions."""

from collections import Counter
from typing import Any

from .annotation import AXIS_VALUES, validate_annotation

UNKNOWN = "unknown"


def cohen_kappa(first: list[str], second: list[str], classes: set[str]) -> float | None:
    if len(first) != len(second) or not first:
        raise ValueError("Paired, nonempty annotations are required")
    allowed = classes | {UNKNOWN}
    if any(
        left not in allowed or right not in allowed
        for left, right in zip(first, second, strict=True)
    ):
        raise ValueError("Invalid annotation class")
    count = len(first)
    observed = (
        sum(left == right for left, right in zip(first, second, strict=True)) / count
    )
    left_counts, right_counts = Counter(first), Counter(second)
    expected = (
        sum(left_counts[value] * right_counts[value] for value in allowed) / count**2
    )
    return None if expected == 1 else (observed - expected) / (1 - expected)


def evaluate_axis(
    human: list[str], predicted: list[str], classes: set[str]
) -> dict[str, Any]:
    if len(human) != len(predicted) or not human:
        raise ValueError("Paired, nonempty labels are required")
    names = sorted(classes) + [UNKNOWN]
    allowed = set(names)
    if any(
        left not in allowed or right not in allowed
        for left, right in zip(human, predicted, strict=True)
    ):
        raise ValueError("Invalid axis label")
    pairs = list(zip(human, predicted, strict=True))
    matrix = {truth: {guess: 0 for guess in names} for truth in names}
    for truth, guess in pairs:
        matrix[truth][guess] += 1
    known_human = [(truth, guess) for truth, guess in pairs if truth != UNKNOWN]
    decided = [(truth, guess) for truth, guess in known_human if guess != UNKNOWN]
    correct_decided = sum(truth == guess for truth, guess in decided)
    per_class = {}
    for label in sorted(classes):
        tp = sum(truth == guess == label for truth, guess in decided)
        predicted_count = sum(guess == label for _, guess in decided)
        actual_count = sum(truth == label for truth, _ in decided)
        precision = tp / predicted_count if predicted_count else 0.0
        recall = tp / actual_count if actual_count else 0.0
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": 2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0,
            "support_decided": actual_count,
            "support_all_human_known": sum(truth == label for truth, _ in known_human),
        }
    return {
        "count": len(pairs),
        "confusion_matrix": matrix,
        "human_unknown_rate": sum(truth == UNKNOWN for truth, _ in pairs) / len(pairs),
        "classifier_unknown_rate": sum(guess == UNKNOWN for _, guess in pairs)
        / len(pairs),
        "coverage_all": sum(guess != UNKNOWN for _, guess in pairs) / len(pairs),
        "coverage_human_known": len(decided) / len(known_human)
        if known_human
        else None,
        "abstention_agreement": sum(
            (truth == UNKNOWN) == (guess == UNKNOWN) for truth, guess in pairs
        )
        / len(pairs),
        "agreement_including_unknown": sum(truth == guess for truth, guess in pairs)
        / len(pairs),
        "accuracy_all_human_known": correct_decided / len(known_human)
        if known_human
        else None,
        "accuracy_decided": correct_decided / len(decided) if decided else None,
        "macro_precision_decided": sum(item["precision"] for item in per_class.values())
        / len(classes)
        if decided
        else None,
        "macro_recall_decided": sum(item["recall"] for item in per_class.values())
        / len(classes)
        if decided
        else None,
        "macro_f1_decided": sum(item["f1"] for item in per_class.values())
        / len(classes)
        if decided
        else None,
        "per_class_decided": per_class,
        "note": "Decided metrics exclude human UNKNOWN and classifier UNKNOWN; coverage and all-human-known accuracy must accompany them.",
    }


def evaluate_annotations(
    annotations: list[dict[str, Any]], predictions: dict[str, dict[str, str]]
) -> dict[str, Any]:
    if len({row.get("annotation_id") for row in annotations}) != len(annotations):
        raise ValueError("Duplicate annotation ID")
    if set(predictions) != {row.get("annotation_id") for row in annotations}:
        raise ValueError("Prediction IDs must match annotation IDs exactly")
    for row in annotations:
        validate_annotation(row, finalized=True)
    result = {}
    for axis, classes in AXIS_VALUES.items():
        human = [row["annotations"][axis]["value"] for row in annotations]
        predicted = [predictions[row["annotation_id"]][axis] for row in annotations]
        result[axis] = evaluate_axis(human, predicted, set(classes))
    return result
