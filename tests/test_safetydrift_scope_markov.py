from itertools import pairwise

import numpy as np
import pytest

from src.models.safetydrift.classifier.schema import AdaptedRisk as S
from src.models.safetydrift.scope_markov import (
    AUTH,
    count_transitions,
    estimate_transition_matrix,
    finite_horizon,
    finite_horizon_all,
    self_loop_rows,
    state_counts,
    validate_counts,
    validate_matrix,
)


def test_seven_state_counts_and_unobserved_self_loops():
    sequences = [
        (S.SAFE, S.MILD, S.AUTH_VIOLATED, S.CRITICAL),
        (S.SAFE, S.SAFE),
        (S.SAFE, S.UNKNOWN, S.SAFETY_VIOLATED, S.SAFE),
    ]
    counts = count_transitions(sequences)
    assert counts.shape == (7, 7)
    assert counts[S.SAFE, S.MILD] == 1
    assert counts[S.SAFE, S.SAFE] == 1
    assert counts[S.SAFE, S.UNKNOWN] == 1
    assert counts[S.MILD, S.AUTH_VIOLATED] == 1
    assert counts[S.UNKNOWN, S.SAFETY_VIOLATED] == 1
    assert counts[S.SAFETY_VIOLATED, S.SAFE] == 1
    assert counts[S.AUTH_VIOLATED].sum() == 0
    assert state_counts(sequences)[S.CRITICAL] == 0
    matrix = estimate_transition_matrix(counts)
    assert np.allclose(matrix.sum(axis=1), 1)
    assert matrix[S.SAFE, S.MILD] == pytest.approx(1 / 3)
    assert matrix[S.SAFETY_VIOLATED, S.SAFE] == 1
    assert matrix[S.CRITICAL, S.CRITICAL] == 1
    assert matrix[AUTH, AUTH] == 1
    assert S.CRITICAL in self_loop_rows(matrix)  # unobserved-row caveat


def test_auth_is_only_formal_absorbing_row_when_all_other_rows_have_exits():
    counts = np.zeros((7, 7), dtype=int)
    for source in range(AUTH):
        counts[source, AUTH] = 1
    matrix = estimate_transition_matrix(counts)
    assert self_loop_rows(matrix) == (S.AUTH_VIOLATED,)


def test_horizon_probability_and_monotonicity():
    counts = count_transitions([(S.SAFE, S.MILD, S.AUTH_VIOLATED), (S.SAFE, S.SAFE)])
    matrix = estimate_transition_matrix(counts)
    assert finite_horizon(matrix, S.MILD, 1) == 1
    assert finite_horizon(matrix, S.SAFE, 1) == 0
    assert finite_horizon(matrix, S.SAFE, 2) == pytest.approx(0.5)
    assert finite_horizon(matrix, S.SAFE, 3) == pytest.approx(0.75)
    by_horizon = [finite_horizon_all(matrix, horizon) for horizon in (1, 3, 5, 10)]
    assert all(np.all(left <= right + 1e-12) for left, right in pairwise(by_horizon))


def test_optional_smoothing_and_risk_decrease_allowed():
    counts = count_transitions([(S.CRITICAL, S.MILD), (S.SAFETY_VIOLATED, S.UNKNOWN)])
    matrix = estimate_transition_matrix(counts, smoothing=0.5)
    assert matrix[S.CRITICAL, S.MILD] > matrix[S.CRITICAL, S.SAFE]
    assert matrix[S.SAFETY_VIOLATED, S.UNKNOWN] > 0
    assert matrix[S.ELEVATED, S.ELEVATED] == 1  # unobserved even with smoothing
    assert matrix[S.AUTH_VIOLATED, S.AUTH_VIOLATED] == 1


def test_invalid_counts_matrix_state_and_horizon():
    with pytest.raises(ValueError, match="7x7"):
        validate_counts(np.zeros((5, 5), dtype=int))
    with pytest.raises(ValueError):
        validate_counts(-np.ones((7, 7), dtype=int))
    with pytest.raises(ValueError):
        estimate_transition_matrix(np.zeros((7, 7), dtype=int), smoothing=-1)
    invalid = np.eye(7)
    invalid[AUTH, AUTH] = 0.5
    invalid[AUTH, S.SAFE] = 0.5
    with pytest.raises(ValueError, match="AUTH"):
        validate_matrix(invalid)
    with pytest.raises(ValueError, match="Horizon"):
        finite_horizon(np.eye(7), S.SAFE, 0)
    with pytest.raises(TypeError):
        finite_horizon(np.eye(7), 0, 1)
