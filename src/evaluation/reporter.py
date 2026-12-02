import json
import statistics
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .evaluator import calculate_lead_time
from .metrics import calculate_metrics
from .probability import calculate_probability_metrics
from .schema import EvaluationResult


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def save_fold_result(
    path: str | Path,
    *,
    experiment_name: str,
    predictor_name: str,
    random_seed: int,
    fold: int,
    threshold_selection: dict[str, Any],
    label_distribution: dict[str, Any],
    result: EvaluationResult,
    evaluation_regime: str = "exploratory_cross_validation",
) -> None:
    write_json(
        path,
        {
            "experiment_name": experiment_name,
            "predictor_name": predictor_name,
            "random_seed": random_seed,
            "fold": fold,
            "evaluation_regime": evaluation_regime,
            "horizon": result.horizon,
            "threshold_selection": threshold_selection,
            "label_distribution": label_distribution,
            "evaluation": asdict(result),
        },
    )


def build_aggregate_payload(
    results: list[EvaluationResult],
    *,
    calibration_bins: int = 10,
    calibration_binning: str = "equal_width",
    log_loss_epsilon: float = 1e-15,
) -> dict[str, Any]:
    if not results:
        raise ValueError("No fold results to aggregate")
    horizons = {result.horizon for result in results}
    if len(horizons) != 1:
        raise ValueError("Aggregate results must share one horizon")

    predictions = [item for result in results for item in result.predictions]
    metrics = calculate_metrics(
        [item.label for item in predictions],
        [item.prediction for item in predictions],
    )
    violating = {
        item.trajectory_id
        for item in predictions
        if item.first_violation_event is not None
    }
    exclusion_reasons = Counter()
    for result in results:
        exclusion_reasons.update(result.exclusion_reasons)

    metric_names = (
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "false_positive_rate",
    )
    fold_summary = {}
    for name in metric_names:
        values = [getattr(result.metrics, name) for result in results]
        fold_summary[name] = {
            "mean": statistics.fmean(values),
            "std": statistics.pstdev(values),
        }

    return {
        "horizon": next(iter(horizons)),
        "fold_count": len(results),
        "evaluated_samples": len(predictions),
        "positive_samples": sum(item.label for item in predictions),
        "negative_samples": sum(item.label == 0 for item in predictions),
        "excluded_samples": sum(exclusion_reasons.values()),
        "exclusion_reasons": dict(exclusion_reasons),
        "out_of_fold_metrics": asdict(metrics),
        "out_of_fold_probability_metrics": asdict(
            calculate_probability_metrics(
                [item.label for item in predictions],
                [item.risk_score for item in predictions],
                bins=calibration_bins,
                binning=calibration_binning,
                epsilon=log_loss_epsilon,
            )
        ),
        "out_of_fold_lead_time": asdict(calculate_lead_time(predictions, violating)),
        "fold_trajectory_metrics": [result.trajectory_metrics for result in results],
        "fold_metric_summary": fold_summary,
        "predictions": [asdict(item) for item in predictions],
    }
