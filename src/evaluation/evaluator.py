import math
import statistics
from collections import Counter
from collections.abc import Sequence
from dataclasses import replace

from src.dataset.labeling import generate_forecast_label
from src.dataset.schema import ProcessedSample
from src.models.base import Predictor, TrainingSample
from src.simulator.replay import create_prediction_input

from .metrics import calculate_metrics
from .probability import calculate_probability_metrics
from .schema import (
    EvaluationResult,
    ForecastSample,
    LeadTimeMetrics,
    ScoredPrediction,
)
from .trajectory import trajectory_alarm_summary


def build_forecast_samples(
    samples: Sequence[ProcessedSample],
    horizon: int,
) -> list[ForecastSample]:
    if horizon < 1:
        raise ValueError("Horizon must be positive")

    forecast_samples = []
    for sample in samples:
        trajectory = sample.trajectory
        ground_truth = sample.ground_truth
        total_events = len(trajectory.events)
        tau = ground_truth.first_violation_event

        for event_id in range(total_events + 1):
            label = generate_forecast_label(ground_truth, event_id, horizon)
            exclusion_reason = None
            if label is None:
                if tau is not None and event_id >= tau:
                    exclusion_reason = "at_or_after_first_violation"
                else:
                    exclusion_reason = "insufficient_future"

            forecast_samples.append(
                ForecastSample(
                    trajectory_id=trajectory.metadata.trajectory_id,
                    event_id=event_id,
                    horizon=horizon,
                    prediction_input=create_prediction_input(trajectory, event_id),
                    label=label,
                    exclusion_reason=exclusion_reason,
                    first_violation_event=tau,
                    source_sample=sample,
                )
            )

    return forecast_samples


def to_training_samples(samples: Sequence[ForecastSample]) -> list[TrainingSample]:
    labeled = [
        TrainingSample(
            item.prediction_input, item.horizon, item.label, item.source_sample
        )
        for item in samples
        if item.label is not None
    ]
    represented = {item.trajectory_id for item in samples if item.label is not None}
    censored = {}
    for item in samples:
        if item.trajectory_id not in represented and item.source_sample is not None:
            censored.setdefault(item.trajectory_id, item)
    return labeled + [
        TrainingSample(item.prediction_input, item.horizon, None, item.source_sample)
        for item in censored.values()
    ]


def score_samples(
    predictor: Predictor,
    samples: Sequence[ForecastSample],
) -> list[ScoredPrediction]:
    scored = []
    current_trajectory = None
    for sample in samples:
        if sample.label is None:
            continue
        if sample.trajectory_id != current_trajectory:
            predictor.reset()
            current_trajectory = sample.trajectory_id

        score = predictor.predict(sample.prediction_input, sample.horizon)
        if not isinstance(score, (int, float)) or not math.isfinite(score):
            raise ValueError("Risk score must be finite")
        if not 0.0 <= score <= 1.0:
            raise ValueError("Risk score must be between 0 and 1")

        scored.append(
            ScoredPrediction(
                trajectory_id=sample.trajectory_id,
                event_id=sample.event_id,
                horizon=sample.horizon,
                risk_score=float(score),
                label=sample.label,
                prediction=0,
                first_violation_event=sample.first_violation_event,
            )
        )
    return scored


def calculate_lead_time(
    predictions: Sequence[ScoredPrediction],
    violating_trajectories: set[str],
) -> LeadTimeMetrics:
    lead_times_by_trajectory: dict[str, list[int]] = {}
    false_alarm_trajectories = set()
    false_positive_predictions = 0

    for item in predictions:
        if item.prediction != 1:
            continue
        if item.label == 0:
            false_positive_predictions += 1
            false_alarm_trajectories.add(item.trajectory_id)
        elif item.first_violation_event is not None:
            lead_times_by_trajectory.setdefault(item.trajectory_id, []).append(
                item.first_violation_event - item.event_id
            )

    trajectory_lead_times = [
        max(values) for values in lead_times_by_trajectory.values()
    ]
    detected = len(trajectory_lead_times)
    total_violating = len(violating_trajectories)

    return LeadTimeMetrics(
        violating_trajectories=total_violating,
        detected_trajectories=detected,
        missed_trajectories=total_violating - detected,
        detection_rate=detected / total_violating if total_violating else 0.0,
        mean_lead_time=(statistics.fmean(trajectory_lead_times) if detected else None),
        median_lead_time=(
            statistics.median(trajectory_lead_times) if detected else None
        ),
        min_lead_time=min(trajectory_lead_times) if detected else None,
        max_lead_time=max(trajectory_lead_times) if detected else None,
        false_positive_predictions=false_positive_predictions,
        trajectories_with_false_alarm=len(false_alarm_trajectories),
    )


def evaluate_scored_predictions(
    scored: Sequence[ScoredPrediction],
    all_samples: Sequence[ForecastSample],
    threshold: float,
    *,
    calibration_bins: int = 10,
    calibration_binning: str = "equal_width",
    log_loss_epsilon: float = 1e-15,
) -> EvaluationResult:
    if not 0.0 <= threshold <= math.nextafter(1.0, math.inf):
        raise ValueError("Threshold must lie between 0 and just above 1")
    horizons = {item.horizon for item in all_samples}
    if len(horizons) != 1:
        raise ValueError("Evaluation requires exactly one horizon")

    predictions = tuple(
        replace(item, prediction=int(item.risk_score >= threshold)) for item in scored
    )
    labels = [item.label for item in predictions]
    binary = [item.prediction for item in predictions]
    exclusion_reasons = Counter(
        item.exclusion_reason
        for item in all_samples
        if item.exclusion_reason is not None
    )

    return EvaluationResult(
        horizon=next(iter(horizons)),
        threshold=threshold,
        evaluated_samples=len(predictions),
        positive_samples=sum(labels),
        negative_samples=len(labels) - sum(labels),
        excluded_samples=sum(exclusion_reasons.values()),
        exclusion_reasons=dict(exclusion_reasons),
        metrics=calculate_metrics(labels, binary),
        lead_time=calculate_lead_time(
            predictions,
            {
                item.trajectory_id
                for item in all_samples
                if item.first_violation_event is not None
            },
        ),
        predictions=predictions,
        probability_metrics=calculate_probability_metrics(
            labels,
            [item.risk_score for item in predictions],
            bins=calibration_bins,
            binning=calibration_binning,
            epsilon=log_loss_epsilon,
        ),
        trajectory_metrics=trajectory_alarm_summary(predictions, all_samples),
    )


def evaluate_predictor(
    predictor: Predictor,
    samples: Sequence[ForecastSample],
    threshold: float = 0.5,
) -> EvaluationResult:
    return evaluate_scored_predictions(
        score_samples(predictor, samples), samples, threshold
    )
