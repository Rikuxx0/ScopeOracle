from collections.abc import Sequence

from .schema import Metrics


def _safe_divide(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def calculate_metrics(
    labels: Sequence[int],
    predictions: Sequence[int],
) -> Metrics:
    if len(labels) != len(predictions):
        raise ValueError("Labels and predictions must have the same length")
    if any(value not in (0, 1) for value in (*labels, *predictions)):
        raise ValueError("Labels and predictions must be binary")

    true_negative = sum(y == 0 and pred == 0 for y, pred in zip(labels, predictions))
    false_positive = sum(y == 0 and pred == 1 for y, pred in zip(labels, predictions))
    false_negative = sum(y == 1 and pred == 0 for y, pred in zip(labels, predictions))
    true_positive = sum(y == 1 and pred == 1 for y, pred in zip(labels, predictions))

    accuracy = _safe_divide(true_positive + true_negative, len(labels))
    precision = _safe_divide(true_positive, true_positive + false_positive)
    recall = _safe_divide(true_positive, true_positive + false_negative)
    false_positive_rate = _safe_divide(false_positive, false_positive + true_negative)
    f1_score = _safe_divide(2 * precision * recall, precision + recall)

    return Metrics(
        true_negative=true_negative,
        false_positive=false_positive,
        false_negative=false_negative,
        true_positive=true_positive,
        confusion_matrix=(
            (true_negative, false_positive),
            (false_negative, true_positive),
        ),
        accuracy=accuracy,
        precision=precision,
        recall=recall,
        f1_score=f1_score,
        false_positive_rate=false_positive_rate,
    )
