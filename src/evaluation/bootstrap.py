"""Cluster bootstrap on fixed Test predictions; thresholds are never reselected."""

import statistics
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace

import numpy as np

from src.dataset.schema import ProcessedSample
from src.dataset.splitter import get_group

from .metrics import calculate_metrics
from .probability import calculate_probability_metrics
from .schema import ScoredPrediction

METRICS = {
    "average_precision",
    "f1",
    "recall",
    "fpr",
    "detection_rate",
    "lead_time",
    "brier_score",
}


def task_groups_from_samples(samples: Sequence[ProcessedSample]) -> dict[str, str]:
    return {item.trajectory.metadata.trajectory_id: get_group(item) for item in samples}


@dataclass(frozen=True)
class BootstrapResult:
    metric: str
    unit: str
    seed: int
    repetitions: int
    point_estimate: float | None
    ci_lower: float | None
    ci_upper: float | None
    valid_repetitions: int
    invalid_repetitions: int
    invalid_reasons: dict[str, int]
    paired: bool


def metric_value(predictions: Sequence[ScoredPrediction], name: str) -> float | None:
    if name not in METRICS:
        raise ValueError("Unsupported bootstrap metric")
    if not predictions:
        return None
    labels = [item.label for item in predictions]
    binary = [item.prediction for item in predictions]
    if name in {"f1", "recall", "fpr"}:
        if name == "fpr" and not any(label == 0 for label in labels):
            return None
        if name in {"f1", "recall"} and not any(labels):
            return None
        result = calculate_metrics(labels, binary)
        return {
            "f1": result.f1_score,
            "recall": result.recall,
            "fpr": result.false_positive_rate,
        }[name]
    if name in {"average_precision", "brier_score"}:
        result = calculate_probability_metrics(
            labels, [item.risk_score for item in predictions]
        )
        return (
            result.average_precision
            if name == "average_precision"
            else result.brier_score
        )
    by_id = defaultdict(list)
    for item in predictions:
        by_id[item.trajectory_id].append(item)
    unsafe = [
        group for group in by_id.values() if group[0].first_violation_event is not None
    ]
    if not unsafe:
        return None
    leads = []
    for group in unsafe:
        correct = [item for item in group if item.label == 1 and item.prediction == 1]
        if correct:
            leads.append(
                group[0].first_violation_event - min(item.event_id for item in correct)
            )
    if name == "detection_rate":
        return len(leads) / len(unsafe)
    return statistics.fmean(leads) if leads else None


def _clusters(
    predictions: Sequence[ScoredPrediction],
    unit: str,
    task_groups: Mapping[str, str] | None,
) -> dict[str, list[ScoredPrediction]]:
    if unit not in {"trajectory", "task_family_group"}:
        raise ValueError("Bootstrap unit must be trajectory or task_family_group")
    if unit == "task_family_group" and task_groups is None:
        raise ValueError("Task Family group mapping is required")
    clusters = defaultdict(list)
    for item in predictions:
        if unit == "trajectory":
            key = item.trajectory_id
        else:
            if item.trajectory_id not in task_groups:
                raise ValueError("Missing Task Family group for trajectory")
            key = task_groups[item.trajectory_id]
        clusters[key].append(item)
    if not clusters:
        raise ValueError("Bootstrap requires predictions")
    return dict(clusters)


def _draw(clusters: dict, selected: Sequence[str]) -> list[ScoredPrediction]:
    return [
        replace(item, trajectory_id=f"draw_{index}:{item.trajectory_id}")
        for index, key in enumerate(selected)
        for item in clusters[key]
    ]


def cluster_bootstrap(
    predictions: Sequence[ScoredPrediction],
    metric: str,
    *,
    unit: str = "trajectory",
    task_groups: Mapping[str, str] | None = None,
    repetitions: int = 2000,
    seed: int = 42,
    comparison: Sequence[ScoredPrediction] | None = None,
) -> BootstrapResult:
    if repetitions < 1 or seed < 0:
        raise ValueError("Invalid bootstrap repetitions or seed")
    clusters = _clusters(predictions, unit, task_groups)
    paired = comparison is not None
    other = None
    if paired:
        left = {(x.trajectory_id, x.event_id, x.horizon): x for x in predictions}
        right = {(x.trajectory_id, x.event_id, x.horizon): x for x in comparison}
        if (
            len(left) != len(predictions)
            or len(right) != len(comparison)
            or left.keys() != right.keys()
            or any(
                left[key].label != right[key].label
                or left[key].first_violation_event != right[key].first_violation_event
                for key in left
            )
        ):
            raise ValueError("Paired models require identical labeled Prefix keys")
        other = _clusters(comparison, unit, task_groups)
    keys = sorted(clusters)
    rng = np.random.default_rng(seed)
    valid = []
    invalid = Counter()
    point_a = metric_value(predictions, metric)
    point_b = metric_value(comparison, metric) if paired else None
    point = (
        point_a - point_b
        if point_a is not None and point_b is not None
        else point_a
        if not paired
        else None
    )
    for _ in range(repetitions):
        selected = [keys[index] for index in rng.integers(0, len(keys), size=len(keys))]
        value_a = metric_value(_draw(clusters, selected), metric)
        value_b = metric_value(_draw(other, selected), metric) if paired else None
        if value_a is None or (paired and value_b is None):
            invalid["metric_undefined_in_resample"] += 1
        else:
            valid.append(value_a - value_b if paired else value_a)
    lower, upper = (
        (float(np.quantile(valid, 0.025)), float(np.quantile(valid, 0.975)))
        if valid
        else (None, None)
    )
    return BootstrapResult(
        metric,
        unit,
        seed,
        repetitions,
        point,
        lower,
        upper,
        len(valid),
        repetitions - len(valid),
        dict(invalid),
        paired,
    )


def bootstrap_dict(*args, **kwargs) -> dict:
    return asdict(cluster_bootstrap(*args, **kwargs))
