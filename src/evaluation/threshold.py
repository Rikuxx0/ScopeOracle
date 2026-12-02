import math
from collections.abc import Sequence

from .metrics import calculate_metrics
from .schema import ScoredPrediction, ThresholdSelection

TIE_BREAK_RULE = "highest_threshold"


def select_threshold(
    predictions: Sequence[ScoredPrediction],
    criterion: str = "f1",
    *,
    alpha: float | None = None,
) -> ThresholdSelection:
    if criterion not in {"f1", "fixed_0.5", "fpr_constrained"}:
        raise ValueError(f"Unsupported threshold criterion: {criterion}")
    if not predictions:
        raise ValueError("Validation predictions are empty")

    if criterion == "fpr_constrained":
        if alpha is None or not math.isfinite(alpha) or not 0 <= alpha <= 1:
            raise ValueError("FPR alpha must lie in [0,1]")
        labels = [item.label for item in predictions]
        negatives = sum(label == 0 for label in labels)
        positives = len(labels) - negatives
        if not negatives or not positives:
            return ThresholdSelection(
                None,
                criterion,
                None,
                "highest_threshold",
                "no_negative_validation" if not negatives else "no_positive_validation",
            )
        scores = {item.risk_score for item in predictions}
        candidates = sorted(
            {math.nextafter(max(scores), math.inf), *scores}, reverse=True
        )
        best = None
        best_recall = -1.0
        best_fpr = None
        for candidate in candidates:
            binary = [int(item.risk_score >= candidate) for item in predictions]
            measured = calculate_metrics(labels, binary)
            if measured.false_positive_rate <= alpha and measured.recall > best_recall:
                best = candidate
                best_recall = measured.recall
                best_fpr = measured.false_positive_rate
        return ThresholdSelection(
            best,
            criterion,
            best_recall,
            "highest_threshold",
            validation_fpr=best_fpr,
            validation_recall=best_recall,
        )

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
