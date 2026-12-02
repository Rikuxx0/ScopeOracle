from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .markov import ABSORBING, _index, validate_matrix
from .schema import RiskLevel


def finite_horizon(
    matrix: NDArray[np.float64], state: RiskLevel, horizon: int
) -> float:
    return float(finite_horizon_all(matrix, horizon)[_index(state)])


def finite_horizon_all(
    matrix: NDArray[np.float64], horizon: int
) -> NDArray[np.float64]:
    matrix = validate_matrix(matrix)
    if not isinstance(horizon, int) or isinstance(horizon, bool) or horizon < 1:
        raise ValueError("Horizon must be a positive integer")
    probabilities = np.linalg.matrix_power(matrix, horizon)[:, ABSORBING]
    return np.clip(probabilities, 0.0, 1.0)


def finite_horizons(
    matrix: NDArray[np.float64], horizons: Iterable[int]
) -> dict[int, NDArray[np.float64]]:
    return {horizon: finite_horizon_all(matrix, horizon) for horizon in horizons}


@dataclass(frozen=True)
class InfiniteHorizonResult:
    q: NDArray[np.float64]
    r: NDArray[np.float64]
    fundamental: NDArray[np.float64]
    absorption_probabilities: NDArray[np.float64]
    expected_steps: NDArray[np.float64]


def infinite_horizon(matrix: NDArray[np.float64]) -> InfiniteHorizonResult:
    """Section 5.3; reject closed nonabsorbing classes rather than pseudoinvert."""
    matrix = validate_matrix(matrix)
    q = matrix[:ABSORBING, :ABSORBING].copy()
    r = matrix[:ABSORBING, ABSORBING:].copy()
    identity_minus_q = np.eye(ABSORBING) - q
    try:
        fundamental = np.linalg.inv(identity_minus_q)
    except np.linalg.LinAlgError as exc:
        raise ValueError("I-Q is singular; absorption is not guaranteed") from exc
    absorption = fundamental @ r
    if not np.allclose(absorption, 1.0, atol=1e-8, rtol=0):
        raise ValueError("Some states cannot reach VIOLATED with probability one")
    return InfiniteHorizonResult(
        q, r, fundamental, absorption, fundamental @ np.ones(ABSORBING)
    )
