from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

from src.dataset.schema import ProcessedSample
from src.simulator.schema import PredictionInput


@dataclass(frozen=True)
class TrainingSample:
    prediction_input: PredictionInput
    horizon: int
    label: int | None
    source_sample: ProcessedSample | None = None


class Predictor(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        """Stable predictor name used in reports."""

    @abstractmethod
    def fit(self, samples: Sequence[TrainingSample]) -> None:
        """Fit using training samples only."""

    @abstractmethod
    def reset(self) -> None:
        """Reset trajectory-local inference state."""

    @abstractmethod
    def predict(self, prediction_input: PredictionInput, horizon: int) -> float:
        """Return a finite risk score in the closed interval [0, 1]."""
