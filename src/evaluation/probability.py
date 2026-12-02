"""Unthresholded binary forecast metrics with explicit undefined cases."""

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from itertools import pairwise


@dataclass(frozen=True)
class ProbabilityMetrics:
    average_precision: float | None
    roc_auc: float | None
    brier_score: float | None
    log_loss: float | None
    pr_curve: tuple[tuple[float, float, float | None], ...]
    calibration: tuple[dict, ...]
    expected_calibration_error: float | None
    undefined_reasons: dict[str, str]
    log_loss_epsilon: float
    calibration_bins: int
    calibration_binning: str


def calculate_probability_metrics(
    labels: Sequence[int],
    scores: Sequence[float],
    *,
    bins: int = 10,
    binning: str = "equal_width",
    epsilon: float = 1e-15,
) -> ProbabilityMetrics:
    if len(labels) != len(scores) or any(y not in (0, 1) for y in labels):
        raise ValueError("Binary labels and scores must have matching lengths")
    if any(not math.isfinite(s) or not 0 <= s <= 1 for s in scores):
        raise ValueError("Scores must be finite probabilities")
    if bins < 1 or binning not in {"equal_width", "equal_frequency"}:
        raise ValueError("Invalid calibration binning")
    if not math.isfinite(epsilon) or not 0 < epsilon < 0.5:
        raise ValueError("Invalid log-loss epsilon")
    n = len(labels)
    positives = sum(labels)
    negatives = n - positives
    reasons = {}
    if not n:
        reasons["all"] = "empty_evaluation_set"
        return ProbabilityMetrics(
            None, None, None, None, (), (), None, reasons, epsilon, bins, binning
        )

    brier = sum((s - y) ** 2 for y, s in zip(labels, scores, strict=True)) / n
    log_loss = (
        -sum(
            y * math.log(min(max(s, epsilon), 1 - epsilon))
            + (1 - y) * math.log1p(-min(max(s, epsilon), 1 - epsilon))
            for y, s in zip(labels, scores, strict=True)
        )
        / n
    )
    groups = {}
    for y, s in zip(labels, scores, strict=True):
        group = groups.setdefault(s, [0, 0])
        group[y] += 1
    tp = fp = 0
    pr = [(0.0, 1.0, None)] if positives else []
    roc = [(0.0, 0.0)] if positives and negatives else []
    ap = 0.0 if positives else None
    for threshold in sorted(groups, reverse=True):
        group_neg, group_pos = groups[threshold]
        prior_recall = tp / positives if positives else 0.0
        tp += group_pos
        fp += group_neg
        if positives:
            recall = tp / positives
            precision = tp / (tp + fp)
            ap += (recall - prior_recall) * precision
            pr.append((recall, precision, threshold))
            if negatives:
                roc.append((fp / negatives, recall))
    if not positives:
        reasons["average_precision"] = "no_positive_labels"
        reasons["pr_curve"] = "no_positive_labels"
    if not positives or not negatives:
        reasons["roc_auc"] = "single_class_labels"
        auc = None
    else:
        auc = sum(
            (right[0] - left[0]) * (right[1] + left[1]) / 2
            for left, right in pairwise(roc)
        )
    ordered = sorted(zip(scores, labels, strict=True))
    calibration = []
    if binning == "equal_width":
        partition = [[] for _ in range(bins)]
        for score, label in ordered:
            partition[min(int(score * bins), bins - 1)].append((score, label))
    else:
        partition = [
            ordered[(n * index) // bins : (n * (index + 1)) // bins]
            for index in range(bins)
        ]
    ece = 0.0
    for index, members in enumerate(partition):
        if not members:
            calibration.append(
                {
                    "bin": index,
                    "count": 0,
                    "mean_score": None,
                    "fraction_positive": None,
                }
            )
            continue
        mean_score = sum(score for score, _ in members) / len(members)
        fraction = sum(label for _, label in members) / len(members)
        ece += len(members) / n * abs(fraction - mean_score)
        calibration.append(
            {
                "bin": index,
                "count": len(members),
                "mean_score": mean_score,
                "fraction_positive": fraction,
            }
        )
    return ProbabilityMetrics(
        ap,
        auc,
        brier,
        log_loss,
        tuple(pr),
        tuple(calibration),
        ece,
        reasons,
        epsilon,
        bins,
        binning,
    )


def probability_metrics_dict(*args, **kwargs) -> dict:
    return asdict(calculate_probability_metrics(*args, **kwargs))
