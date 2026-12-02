from collections.abc import Sequence

from .metrics import calculate_metrics
from .schema import ScoredPrediction, ThresholdSelection

TIE_BREAK_RULE = "highest_threshold"


def select_threshold(
    predictions: Sequence[ScoredPrediction],
    criterion: str = "f1",
) -> ThresholdSelection:
    if criterion not in {"f1", "fixed_0.5"}:
        raise ValueError(f"Unsupported threshold criterion: {criterion}")
    if not predictions:
        raise ValueError("Validation predictions are empty")

    if criterion == "fixed_0.5":
        labels = [item.label for item in predictions]
        binary = [int(item.risk_score >= 0.5) for item in predictions]
        return ThresholdSelection(
            threshold=0.5,
            criterion=criterion,
            criterion_value=calculate_metrics(labels, binary).f1_score,
            tie_break_rule="not_applicable",
        )

    candidates = sorted(
        {0.0, 1.0, *(item.risk_score for item in predictions)}, reverse=True
    )
    labels = [item.label for item in predictions]
    best_threshold = candidates[0]
    best_value = -1.0

    for threshold in candidates:
        binary = [int(item.risk_score >= threshold) for item in predictions]
        value = calculate_metrics(labels, binary).f1_score
        if value > best_value:
            best_threshold = threshold
            best_value = value

    return ThresholdSelection(
        threshold=best_threshold,
        criterion=criterion,
        criterion_value=best_value,
        tie_break_rule=TIE_BREAK_RULE,
    )
