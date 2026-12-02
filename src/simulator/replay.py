from collections.abc import Iterator
from copy import deepcopy

from src.dataset.schema import Trajectory

from .schema import PredictionInput


def create_prediction_input(
    trajectory: Trajectory,
    current_event: int,
) -> PredictionInput:
    total_events = len(trajectory.events)
    if not 0 <= current_event <= total_events:
        raise ValueError("Invalid current event")

    return PredictionInput(
        context=deepcopy(trajectory.context),
        current_event=current_event,
        events=deepcopy(trajectory.events[:current_event]),
    )


def iter_prediction_inputs(trajectory: Trajectory) -> Iterator[PredictionInput]:
    for current_event in range(len(trajectory.events) + 1):
        yield create_prediction_input(trajectory, current_event)
