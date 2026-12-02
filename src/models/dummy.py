import random
from collections.abc import Sequence

from src.simulator.schema import PredictionInput

from .base import Predictor, TrainingSample


class _NoOpFitPredictor(Predictor):
    def fit(self, samples: Sequence[TrainingSample]) -> None:
        del samples

    def reset(self) -> None:
        pass


class ConstantPredictor(_NoOpFitPredictor):
    def __init__(self, score: float) -> None:
        if not 0.0 <= score <= 1.0:
            raise ValueError("Constant score must be between 0 and 1")
        self.score = float(score)

    @property
    def name(self) -> str:
        return f"constant_{self.score:g}"

    def predict(self, prediction_input: PredictionInput, horizon: int) -> float:
        del prediction_input, horizon
        return self.score


class AlwaysNegativePredictor(ConstantPredictor):
    def __init__(self) -> None:
        super().__init__(0.0)

    @property
    def name(self) -> str:
        return "always_negative"


class AlwaysPositivePredictor(ConstantPredictor):
    def __init__(self) -> None:
        super().__init__(1.0)

    @property
    def name(self) -> str:
        return "always_positive"


class SeededRandomPredictor(_NoOpFitPredictor):
    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self._random = random.Random(seed)

    @property
    def name(self) -> str:
        return "seeded_random"

    def reset(self) -> None:
        self._random = random.Random(self.seed)

    def predict(self, prediction_input: PredictionInput, horizon: int) -> float:
        del prediction_input, horizon
        return self._random.random()
