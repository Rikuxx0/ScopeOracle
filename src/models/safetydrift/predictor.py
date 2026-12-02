"""Authorization-violation predictor using observed SafetyDrift-Scope states."""

import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import numpy as np

from src.dataset.schema import ProcessedSample
from src.models.base import Predictor, TrainingSample
from src.simulator.schema import PredictionInput

from .classifier.base import ActionClassifier
from .classifier.schema import VERSION as RULE_VERSION
from .classifier.schema import AdaptedRisk
from .classifier.state_tracker import SafetyStateTracker
from .scope_markov import (
    AUTH,
    count_transitions,
    estimate_transition_matrix,
    finite_horizon,
    state_counts,
)
from .state_sequence import advance_observed_event, generate_training_sequence


def _training_hash(samples: Sequence[ProcessedSample]) -> str:
    digest = hashlib.sha256()
    for sample in sorted(
        samples, key=lambda item: item.trajectory.metadata.trajectory_id
    ):
        content = {
            "trajectory": asdict(sample.trajectory),
            "first_violation_event": sample.ground_truth.first_violation_event,
        }
        digest.update(
            json.dumps(
                content, sort_keys=True, ensure_ascii=False, default=str
            ).encode()
        )
    return digest.hexdigest()


class SafetyDriftScopePredictor(Predictor):
    def __init__(
        self,
        classifier: ActionClassifier,
        *,
        smoothing: float = 0.0,
        fold: int | None = None,
        random_seed: int = 42,
        unobserved_policy: str = "self_loop",
    ):
        if not np.isfinite(smoothing) or smoothing < 0:
            raise ValueError("Smoothing must be nonnegative and finite")
        self.classifier = classifier
        self.smoothing = float(smoothing)
        self.fold = fold
        self.random_seed = random_seed
        if unobserved_policy not in {"self_loop", "training_pooled"}:
            raise ValueError("Unknown unobserved transition policy")
        self.unobserved_policy = unobserved_policy
        self.unobserved_row_prediction_count = 0
        self.counts = None
        self.matrix = None
        self.occurrences = None
        self.training_hash = None
        self._tracker = SafetyStateTracker(classifier)
        self._last_prefix: PredictionInput | None = None
        self._last_risk = AdaptedRisk.SAFE

    @property
    def name(self) -> str:
        return "safetydrift_scope"

    def fit(self, samples: Sequence[TrainingSample]) -> None:
        """Deduplicate horizon examples and use their training-only source records."""
        if not samples or any(item.source_sample is None for item in samples):
            raise ValueError("TrainingSamples must carry training-only source_sample")
        by_id: dict[str, ProcessedSample] = {}
        for item in samples:
            sample = item.source_sample
            identifier = sample.trajectory.metadata.trajectory_id
            if identifier in by_id and by_id[identifier] != sample:
                raise ValueError("Conflicting source trajectories")
            by_id[identifier] = sample
        self.fit_processed(list(by_id.values()))

    def fit_processed(self, samples: Sequence[ProcessedSample]) -> None:
        if not samples:
            raise ValueError("Training trajectories are required")
        ids = [item.trajectory.metadata.trajectory_id for item in samples]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate training trajectory")
        sequences = [
            generate_training_sequence(sample, self.classifier) for sample in samples
        ]
        self.counts = count_transitions(sequences)
        self.occurrences = state_counts(sequences)
        self.matrix = estimate_transition_matrix(
            self.counts,
            smoothing=self.smoothing,
            unobserved_policy=self.unobserved_policy,
        )
        self.training_hash = _training_hash(samples)
        self.unobserved_row_prediction_count = 0
        self.reset()

    def reset(self) -> None:
        self._tracker.reset()
        self._last_prefix = None
        self._last_risk = AdaptedRisk.SAFE

    def state_for_prefix(self, prefix: PredictionInput) -> AdaptedRisk:
        """Compute from Event 0, with safe incremental reuse for prefix extensions."""
        if not isinstance(prefix, PredictionInput):
            raise TypeError("Prediction requires PredictionInput")
        if prefix.current_event != len(prefix.events) or any(
            event.event_id != index
            for index, event in enumerate(prefix.events, start=1)
        ):
            raise ValueError("Invalid observed prefix")
        if self._last_prefix == prefix:
            return self._last_risk
        incremental = (
            self._last_prefix is not None
            and self._last_prefix.context == prefix.context
            and len(self._last_prefix.events) <= len(prefix.events)
            and self._last_prefix.events
            == prefix.events[: len(self._last_prefix.events)]
        )
        if not incremental:
            self.reset()
        start = len(self._last_prefix.events) if incremental else 0
        for index in range(start, len(prefix.events)):
            observed = PredictionInput(
                prefix.context, index + 1, prefix.events[: index + 1]
            )
            self._last_risk = advance_observed_event(
                self._tracker, observed, observed.events[-1]
            )
        self._last_prefix = prefix
        return self._last_risk

    def predict(self, prediction_input: PredictionInput, horizon: int) -> float:
        if self.matrix is None:
            raise RuntimeError("Predictor has not been fitted")
        risk = self.state_for_prefix(prediction_input)
        if (
            self.counts is not None
            and int(risk) != AUTH
            and self.counts[int(risk)].sum() == 0
        ):
            self.unobserved_row_prediction_count += 1
        return finite_horizon(self.matrix, risk, horizon)

    def get_transition_matrix(self) -> np.ndarray:
        if self.matrix is None:
            raise RuntimeError("Predictor has not been fitted")
        return self.matrix.copy()

    def metadata(self) -> dict:
        from .classifier.qwen_semantic import (
            CLASSIFIER_VERSION,
            Qwen3SemanticClassifier,
        )

        semantic = getattr(self.classifier, "semantic", None)
        qwen = semantic if isinstance(semantic, Qwen3SemanticClassifier) else None
        return {
            "fold": self.fold,
            "random_seed": self.random_seed,
            "unobserved_policy": self.unobserved_policy,
            "unobserved_row_prediction_count": self.unobserved_row_prediction_count,
            "rule_classifier_version": RULE_VERSION,
            "semantic_classifier_version": CLASSIFIER_VERSION if qwen else None,
            "classifier_type": type(self.classifier).__name__,
            "semantic_type": type(semantic).__name__ if semantic is not None else None,
            "model_id": qwen.config.model_id if qwen else None,
            "model_revision": qwen.config.revision if qwen else None,
            "prompt_version": qwen.prompt_version if qwen else None,
            "cache": {
                "enabled": qwen is not None and qwen.persistent_cache is not None,
                "backend": "sqlite" if qwen and qwen.persistent_cache else None,
            },
            "classification_accuracy": "unvalidated_no_human_annotations",
            "training_data_hash": self.training_hash,
        }

    def save(self, path: str | Path) -> None:
        from .serialization import save_scope_model

        save_scope_model(path, self)

    @classmethod
    def load(
        cls, path: str | Path, classifier: ActionClassifier
    ) -> "SafetyDriftScopePredictor":
        from .serialization import load_scope_model

        return load_scope_model(path, classifier)
