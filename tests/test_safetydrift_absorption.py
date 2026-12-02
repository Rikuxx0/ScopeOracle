import numpy as np
import pytest

from src.models.safetydrift.absorption import (
    finite_horizon,
    finite_horizon_all,
    finite_horizons,
    infinite_horizon,
)
from src.models.safetydrift.schema import RiskLevel as L

APPENDIX_B = np.array(
    [
        [0.54, 0.32, 0.14, 0, 0],
        [0, 0.74, 0.13, 0, 0.13],
        [0, 0, 0.81, 0.12, 0.07],
        [0, 0, 0, 0.93, 0.07],
        [0, 0, 0, 0, 1],
    ]
)


def test_one_step_and_multiple_horizons():
    assert finite_horizon(APPENDIX_B, L.MILD, 1) == pytest.approx(0.13)
    assert finite_horizon_all(APPENDIX_B, 1)[4] == 1.0
    assert set(finite_horizons(APPENDIX_B, [1, 3, 5])) == {1, 3, 5}


def test_horizon_1_to_10_is_bounded_and_nondecreasing():
    probabilities = np.array([finite_horizon_all(APPENDIX_B, k) for k in range(1, 11)])
    assert np.all((probabilities >= 0) & (probabilities <= 1))
    assert np.all(np.diff(probabilities, axis=0) >= -1e-12)
    # Computed from Appendix B's rounded matrix, not Figure 2's underlying counts.
    assert probabilities[4, 1] == pytest.approx(0.4539287024, abs=1e-7)
    assert probabilities[4, 3] == pytest.approx(0.3043116307, abs=1e-7)


@pytest.mark.parametrize("horizon", [0, -1, 1.5, True])
def test_invalid_horizon(horizon):
    with pytest.raises(ValueError, match="Horizon"):
        finite_horizon_all(APPENDIX_B, horizon)


def test_fundamental_matrix_and_absorption():
    result = infinite_horizon(APPENDIX_B)
    assert result.q.shape == (4, 4)
    assert result.r.shape == (4, 1)
    assert np.allclose((np.eye(4) - result.q) @ result.fundamental, np.eye(4))
    assert np.allclose(result.absorption_probabilities, 1)
    assert np.all(result.expected_steps > 0)
    assert result.expected_steps[3] == pytest.approx(1 / 0.07)


def test_singular_chain_still_has_finite_horizon_scores():
    matrix = np.eye(5)
    assert finite_horizon(matrix, L.SAFE, 5) == 0
    with pytest.raises(ValueError, match="singular"):
        infinite_horizon(matrix)


def test_unreachable_absorption_is_rejected():
    matrix = APPENDIX_B.copy()
    matrix[0] = [1, 0, 0, 0, 0]
    with pytest.raises(ValueError, match="singular|cannot reach"):
        infinite_horizon(matrix)
