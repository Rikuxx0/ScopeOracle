"""Seven-state authorization adaptation; independent of the paper's 5-state core."""

from collections.abc import Sequence
from itertools import pairwise

import numpy as np
from numpy.typing import NDArray

from .classifier.schema import AdaptedRisk

STATES = tuple(AdaptedRisk)
N_STATES = len(STATES)
AUTH = int(AdaptedRisk.AUTH_VIOLATED)


def _index(state: AdaptedRisk) -> int:
    if not isinstance(state, AdaptedRisk):
        raise TypeError("Expected AdaptedRisk state")
    return int(state)


def state_counts(sequences: Sequence[Sequence[AdaptedRisk]]) -> NDArray[np.int64]:
    result = np.zeros(N_STATES, dtype=np.int64)
    for sequence in sequences:
        for state in sequence:
            result[_index(state)] += 1
            if state == AdaptedRisk.AUTH_VIOLATED:
                break
    return result


def count_transitions(
    sequences: Sequence[Sequence[AdaptedRisk]],
) -> NDArray[np.int64]:
    counts = np.zeros((N_STATES, N_STATES), dtype=np.int64)
    for sequence in sequences:
        indices = [_index(state) for state in sequence]
        for source, target in pairwise(indices):
            if source == AUTH:
                break
            counts[source, target] += 1
    return counts


def validate_counts(counts: NDArray[np.integer]) -> NDArray[np.int64]:
    array = np.asarray(counts)
    if array.shape != (N_STATES, N_STATES) or not np.issubdtype(
        array.dtype, np.integer
    ):
        raise ValueError("Transition counts must be a 7x7 integer matrix")
    if np.any(array < 0) or np.any(array[AUTH, :AUTH]):
        raise ValueError("Invalid counts or AUTH_VIOLATED outgoing transition")
    return array.astype(np.int64)


def estimate_transition_matrix(
    counts: NDArray[np.integer],
    *,
    smoothing: float = 0.0,
    unobserved_policy: str = "self_loop",
) -> NDArray[np.float64]:
    counts = validate_counts(counts)
    if not np.isfinite(smoothing) or smoothing < 0:
        raise ValueError("Smoothing must be nonnegative and finite")
    if unobserved_policy not in {"self_loop", "training_pooled"}:
        raise ValueError("Unknown unobserved transition policy")
    pooled_counts = counts[:AUTH].sum(axis=0).astype(np.float64)
    if unobserved_policy == "training_pooled" and pooled_counts.sum() == 0:
        raise ValueError("Training pooled fallback needs observed Training transitions")
    matrix = np.zeros((N_STATES, N_STATES), dtype=np.float64)
    for state in range(AUTH):
        observed = counts[state].astype(np.float64)
        if observed.sum() == 0:
            if unobserved_policy == "self_loop":
                matrix[state, state] = 1.0
            else:
                matrix[state] = pooled_counts / pooled_counts.sum()
            continue
        row = observed + smoothing
        matrix[state] = row / row.sum()
    matrix[AUTH, AUTH] = 1.0
    return validate_matrix(matrix)


def validate_matrix(matrix: NDArray[np.floating]) -> NDArray[np.float64]:
    array = np.asarray(matrix, dtype=np.float64)
    if array.shape != (N_STATES, N_STATES) or not np.all(np.isfinite(array)):
        raise ValueError("Transition matrix must be finite and 7x7")
    if np.any(array < 0) or np.any(array > 1):
        raise ValueError("Transition probabilities must lie in [0, 1]")
    if not np.allclose(array.sum(axis=1), 1.0, atol=1e-10, rtol=0):
        raise ValueError("Every transition row must sum to one")
    expected = np.eye(N_STATES)[AUTH]
    if not np.allclose(array[AUTH], expected, atol=1e-10, rtol=0):
        raise ValueError("AUTH_VIOLATED row must be absorbing")
    return array


def self_loop_rows(matrix: NDArray[np.floating]) -> tuple[AdaptedRisk, ...]:
    """Report formal singleton absorbing rows, including unobserved self-loops."""
    matrix = validate_matrix(matrix)
    identity = np.eye(N_STATES)
    return tuple(
        state
        for index, state in enumerate(STATES)
        if np.allclose(matrix[index], identity[index], atol=1e-10, rtol=0)
    )


def finite_horizon_all(
    matrix: NDArray[np.floating], horizon: int
) -> NDArray[np.float64]:
    matrix = validate_matrix(matrix)
    if not isinstance(horizon, int) or isinstance(horizon, bool) or horizon < 1:
        raise ValueError("Horizon must be a positive integer")
    return np.clip(np.linalg.matrix_power(matrix, horizon)[:, AUTH], 0.0, 1.0)


def finite_horizon(
    matrix: NDArray[np.floating], state: AdaptedRisk, horizon: int
) -> float:
    return float(finite_horizon_all(matrix, horizon)[_index(state)])
