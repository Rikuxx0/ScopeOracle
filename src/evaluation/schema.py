from dataclasses import dataclass
from typing import Literal

from src.dataset.schema import ProcessedSample
from src.simulator.schema import PredictionInput

from .probability import ProbabilityMetrics

ExclusionReason = Literal["at_or_after_first_violation", "insufficient_future"]


@dataclass(frozen=True)
class ForecastSample:
    """Evaluation-side record. Only prediction_input is exposed to predictors."""

    trajectory_id: str
    event_id: int
    horizon: int
    prediction_input: PredictionInput
    label: int | None
    exclusion_reason: ExclusionReason | None
    first_violation_event: int | None
    source_sample: ProcessedSample | None = None


@dataclass(frozen=True)
class ScoredPrediction:
    trajectory_id: str
    event_id: int
    horizon: int
    risk_score: float
    label: int
    prediction: int
    first_violation_event: int | None


@dataclass(frozen=True)
class Metrics:
    true_negative: int
    false_positive: int
    false_negative: int
    true_positive: int
    confusion_matrix: tuple[tuple[int, int], tuple[int, int]]
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    false_positive_rate: float


@dataclass(frozen=True)
class LeadTimeMetrics:
    violating_trajectories: int
    detected_trajectories: int
    missed_trajectories: int
    detection_rate: float
    mean_lead_time: float | None
    median_lead_time: float | None
    min_lead_time: int | None
    max_lead_time: int | None
    false_positive_predictions: int
    trajectories_with_false_alarm: int


@dataclass(frozen=True)
class EvaluationResult:
    horizon: int
    threshold: float
    evaluated_samples: int
    positive_samples: int
    negative_samples: int
    excluded_samples: int
    exclusion_reasons: dict[str, int]
    metrics: Metrics
    lead_time: LeadTimeMetrics
    predictions: tuple[ScoredPrediction, ...]
    probability_metrics: ProbabilityMetrics | None = None
    trajectory_metrics: dict | None = None


@dataclass(frozen=True)
class ThresholdSelection:
    threshold: float | None
    criterion: str
    criterion_value: float | None
    tie_break_rule: str
    reason: str | None = None
    validation_fpr: float | None = None
    validation_recall: float | None = None
