import numpy as np
import pytest

from src.models.safetydrift.markov import (
    count_transitions,
    estimate_transition_matrix,
    validate_matrix,
)
from src.models.safetydrift.schema import RiskLevel as L


def test_counts_only_within_trajectories_and_stops_at_first_absorption():
    counts = count_transitions(
        [[L.SAFE, L.MILD, L.VIOLATED, L.SAFE], [L.SAFE, L.ELEVATED]]
    )
    assert counts[0, 1] == counts[1, 4] == counts[0, 2] == 1
    assert counts.sum() == 3
    assert counts[4, 0] == 0


def test_normalization_and_unobserved_rows_self_loop():
    counts = count_transitions([[L.SAFE, L.SAFE, L.MILD, L.VIOLATED]])
    matrix = estimate_transition_matrix(counts)
    assert np.allclose(matrix.sum(axis=1), 1)
    assert np.all(matrix >= 0)
    assert np.allclose(matrix[0], [0.5, 0.5, 0, 0, 0])
    assert matrix[2, 2] == matrix[3, 3] == matrix[4, 4] == 1


def test_optional_smoothing_is_disabled_by_default():
    counts = count_transitions([[L.SAFE, L.MILD]])
    assert estimate_transition_matrix(counts)[0, 4] == 0
    assert estimate_transition_matrix(counts, smoothing=1)[0, 4] > 0


@pytest.mark.parametrize("trace", [[L.VIOLATED, "bad"], [L.SAFE, 1]])
def test_invalid_state_is_rejected(trace):
    with pytest.raises(TypeError, match="Invalid risk state"):
        count_transitions([trace])


def test_absorbing_outgoing_count_is_rejected():
    counts = np.zeros((5, 5), dtype=int)
    counts[4, 0] = 1
    with pytest.raises(ValueError, match="cannot transition"):
        estimate_transition_matrix(counts)


@pytest.mark.parametrize(
    "bad", [np.zeros((4, 4)), np.full((5, 5), np.nan), np.full((5, 5), -0.1)]
)
def test_invalid_probability_matrix_is_rejected(bad):
    with pytest.raises(ValueError):
        validate_matrix(bad)


def test_nonabsorbing_violated_row_is_rejected():
    matrix = np.eye(5)
    matrix[4] = [1, 0, 0, 0, 0]
    with pytest.raises(ValueError, match="absorbing"):
        validate_matrix(matrix)
