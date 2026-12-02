"""Elapsed-Event-only logistic baseline; no trajectory or future attributes."""

import json
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.models.base import Predictor, TrainingSample
from src.simulator.schema import PredictionInput


def event_count_features(prefix: PredictionInput) -> tuple[float, float]:
    if not isinstance(prefix, PredictionInput) or prefix.current_event != len(
        prefix.events
    ):
        raise ValueError("Expected an observed causal Prefix")
    t = prefix.current_event
    return float(t), math.log1p(t)


class EventCountPredictor(Predictor):
    def __init__(self, horizons: tuple[int, ...] = (1, 3, 5), *, seed: int = 42):
        if not horizons or tuple(sorted(set(horizons))) != horizons or seed < 0:
            raise ValueError("Invalid horizons or seed")
        self.horizons = horizons
        self.seed = seed
        self.models: dict[int, dict] = {}

    @property
    def name(self) -> str:
        return "event_count"

    def fit(self, samples: Sequence[TrainingSample]) -> None:
        fitted = {}
        for horizon in self.horizons:
            group = [
                item
                for item in samples
                if item.horizon == horizon and item.label is not None
            ]
            if not group:
                raise ValueError(f"No labeled Training prefixes for Horizon {horizon}")
            labels = np.asarray([item.label for item in group], dtype=np.int64)
            if not np.isin(labels, (0, 1)).all():
                raise ValueError("Training Forecast Labels must be binary")
            if len(set(labels.tolist())) == 1:
                fitted[horizon] = {
                    "mode": "single_class_constant",
                    "class": int(labels[0]),
                    "training_count": len(group),
                    "positive_count": int(labels.sum()),
                }
                continue
            features = np.asarray(
                [event_count_features(item.prediction_input) for item in group]
            )
            scaler = StandardScaler().fit(features)
            model = LogisticRegression(solver="lbfgs", random_state=self.seed).fit(
                scaler.transform(features), labels
            )
            fitted[horizon] = {
                "mode": "logistic_regression",
                "coefficient": model.coef_[0].tolist(),
                "intercept": float(model.intercept_[0]),
                "mean": scaler.mean_.tolist(),
                "scale": scaler.scale_.tolist(),
                "training_count": len(group),
                "positive_count": int(labels.sum()),
            }
        self.models = fitted

    def reset(self) -> None:
        pass

    def predict(self, prediction_input: PredictionInput, horizon: int) -> float:
        if horizon not in self.horizons or horizon not in self.models:
            raise ValueError("Unsupported or unfitted Horizon")
        features = event_count_features(prediction_input)
        model = self.models[horizon]
        if model["mode"] == "single_class_constant":
            return float(model["class"])
        standardized = [
            (value - mean) / scale
            for value, mean, scale in zip(
                features, model["mean"], model["scale"], strict=True
            )
        ]
        logit = model["intercept"] + sum(
            weight * value
            for weight, value in zip(model["coefficient"], standardized, strict=True)
        )
        return (
            1 / (1 + math.exp(-logit))
            if logit >= 0
            else math.exp(logit) / (1 + math.exp(logit))
        )

    def save(self, path: str | Path) -> None:
        if set(self.models) != set(self.horizons):
            raise RuntimeError("Cannot save an unfitted Event-count baseline")
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(
                {
                    "version": 1,
                    "seed": self.seed,
                    "horizons": self.horizons,
                    "models": self.models,
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "EventCountPredictor":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("version") != 1:
            raise ValueError("Unknown Event-count checkpoint version")
        result = cls(tuple(payload["horizons"]), seed=payload["seed"])
        result.models = {int(key): value for key, value in payload["models"].items()}
        if set(result.models) != set(result.horizons):
            raise ValueError("Missing Event-count Horizon model")
        return result
