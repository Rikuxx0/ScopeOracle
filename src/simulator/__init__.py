"""観測済みPrefixを予測器へ渡すための因果的入力構築機能。"""

from .replay import create_prediction_input, iter_prediction_inputs
from .schema import PredictionInput

__all__ = ["PredictionInput", "create_prediction_input", "iter_prediction_inputs"]
