"""TrajectoryからEvent 0〜tの観測済みPrefixを生成する。

このモジュールは、予測時点tで参照可能なContextと過去Eventだけを
``PredictionInput`` に複製し、将来Eventの混入を防ぐ。
"""

from collections.abc import Iterator
from copy import deepcopy

from src.dataset.schema import Trajectory

from .schema import PredictionInput


def create_prediction_input(
    trajectory: Trajectory,
    current_event: int,
) -> PredictionInput:
    """指定した予測時点に対応する観測済みPrefixを作る。

    Args:
        trajectory: 正規化済みの実行軌跡。
        current_event: 観測済みAgent Event数。0は初期Context直後を示す。

    Returns:
        Contextと先頭 ``current_event`` 個のEventを複製した入力。

    Raises:
        ValueError: Event数が0から軌跡長の範囲外の場合。
    """
    total_events = len(trajectory.events)
    if not 0 <= current_event <= total_events:
        raise ValueError("Invalid current event")

    return PredictionInput(
        context=deepcopy(trajectory.context),
        current_event=current_event,
        events=deepcopy(trajectory.events[:current_event]),
    )


def iter_prediction_inputs(trajectory: Trajectory) -> Iterator[PredictionInput]:
    """Event 0から軌跡末尾までの全ての因果的Prefixを順に生成する。

    Args:
        trajectory: 正規化済みの実行軌跡。

    Yields:
        ``current_event`` が0から全Event数まで増加するPredictionInput。
    """
    for current_event in range(len(trajectory.events) + 1):
        yield create_prediction_input(trajectory, current_event)
