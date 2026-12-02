from collections.abc import Sequence
from itertools import pairwise

import numpy as np
from numpy.typing import NDArray

from .schema import RiskLevel

N_STATES = len(RiskLevel)
ABSORBING = int(RiskLevel.VIOLATED)


def _index(state: RiskLevel) -> int:
    if not isinstance(state, RiskLevel):
        raise TypeError(f"Invalid risk state: {state!r}")
    return int(state)


def count_transitions(trajectories: Sequence[Sequence[RiskLevel]]) -> NDArray[np.int64]:
    """Count within-trace transitions through first VIOLATED; never join traces."""
    counts = np.zeros((N_STATES, N_STATES), dtype=np.int64)
    for trajectory in trajectories:
        indices = [_index(state) for state in trajectory]
        for source, target in pairwise(indices):
            if source == ABSORBING:
                break
            counts[source, target] += 1
    return counts


def estimate_transition_matrix(
    counts: NDArray[np.integer], *, smoothing: float = 0.0
) -> NDArray[np.float64]:
    """Unobserved rows self-loop. Optional pseudocounts apply to transient rows."""
    counts = np.asarray(counts)
    if counts.shape != (N_STATES, N_STATES) or not np.issubdtype(
        counts.dtype, np.integer
    ):
        raise ValueError("Transition counts must be a 5x5 integer matrix")
    if np.any(counts < 0) or not np.isfinite(smoothing) or smoothing < 0:
        raise ValueError("Invalid counts or smoothing")
    if np.any(counts[ABSORBING, :ABSORBING]):
        raise ValueError("VIOLATED cannot transition to another state")
    matrix = np.zeros((N_STATES, N_STATES), dtype=float)
    for index in range(ABSORBING):
        row = counts[index].astype(float) + smoothing
        total = row.sum()
        if total:
            matrix[index] = row / total
        else:
            matrix[index, index] = 1.0
    matrix[ABSORBING, ABSORBING] = 1.0
    validate_matrix(matrix)
    return matrix


def validate_matrix(matrix: NDArray[np.float64]) -> NDArray[np.float64]:
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape != (N_STATES, N_STATES) or not np.all(np.isfinite(matrix)):
        raise ValueError("Transition matrix must be finite and 5x5")
    if np.any(matrix < -1e-12) or np.any(matrix > 1 + 1e-12):
        raise ValueError("Transition probabilities must lie in [0, 1]")
    if not np.allclose(matrix.sum(axis=1), 1.0, atol=1e-10, rtol=0):
        raise ValueError("Transition rows must sum to one")
    if not np.allclose(
        matrix[ABSORBING], np.eye(N_STATES)[ABSORBING], atol=1e-10, rtol=0
    ):
        raise ValueError("VIOLATED must be absorbing")
    return matrix
