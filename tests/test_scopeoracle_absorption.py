"""Independent checks of finite-horizon absorbing-chain mathematics."""

import numpy as np
import pytest
import torch

from src.models.proposed.absorption import (
    absorption_by_matrix_power,
    absorption_by_transient_matrix,
    absorption_probabilities,
)
from src.models.proposed.transition import AbsorbingTransition


def known_chain(dtype=torch.float64):
    initial = torch.tensor([0.75, 0.25, 0.0], dtype=dtype)
    transition = torch.tensor(
        [[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.0, 0.0, 1.0]], dtype=dtype
    )
    return initial, transition


def test_known_chain_matches_independent_reference():
    initial, transition = known_chain()
    observed = absorption_probabilities(initial, transition, (0, 1, 3, 5))
    assert observed[0].item() == 0
    assert observed[1].item() == pytest.approx(0.15, abs=1e-12)
    state = np.array([0.75, 0.25, 0.0])
    matrix = np.array([[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0, 0, 1]])
    expected = {0: 0.0}
    for step in range(1, 6):
        state = state @ matrix
        expected[step] = state[-1]
    np.testing.assert_allclose(
        observed.numpy(), [expected[h] for h in (0, 1, 3, 5)], atol=1e-12
    )


def test_matrix_power_transient_formula_and_multi_horizon_agree():
    initial, transition = known_chain()
    multi = absorption_probabilities(initial, transition, (0, 1, 3, 5))
    for index, horizon in enumerate((0, 1, 3, 5)):
        torch.testing.assert_close(
            multi[index],
            absorption_probabilities(initial, transition, (horizon,))[0],
            atol=1e-12,
            rtol=0,
        )
        torch.testing.assert_close(
            multi[index],
            absorption_by_matrix_power(initial, transition, horizon),
            atol=1e-12,
            rtol=0,
        )
        torch.testing.assert_close(
            multi[index],
            absorption_by_transient_matrix(initial[:2], transition, horizon),
            atol=1e-12,
            rtol=0,
        )


def test_batch_single_and_monotonicity():
    torch.manual_seed(9)
    matrix = AbsorbingTransition(4)()
    membership = torch.softmax(torch.randn(2, 5, 4), -1)
    initial = torch.cat((membership, torch.zeros(2, 5, 1)), -1)
    output = absorption_probabilities(initial, matrix, (0, 1, 3, 5))
    assert output.shape == (2, 5, 4)
    assert torch.all(output >= 0) and torch.all(output <= 1)
    assert torch.all(output[..., 0] == 0)
    assert torch.all(output[..., 0] <= output[..., 1])
    assert torch.all(output[..., 1] <= output[..., 2])
    assert torch.all(output[..., 2] <= output[..., 3])
    torch.testing.assert_close(
        output[0, 0], absorption_probabilities(initial[0, 0], matrix, (0, 1, 3, 5))
    )


def test_small_absorption_stays_numerically_visible():
    initial = torch.tensor([1.0, 0.0], dtype=torch.float32)
    matrix = torch.tensor([[1 - 1e-8, 1e-8], [0, 1]], dtype=torch.float32)
    direct = absorption_probabilities(initial, matrix, (1,))[0]
    assert direct.item() == pytest.approx(1e-8, rel=1e-5)
    # Subtraction-based Q reference loses this tiny value in float32.
    assert absorption_by_transient_matrix(initial[:1], matrix, 1).item() == 0


def test_permutation_symmetry_of_latent_state_numbers():
    initial, transition = known_chain()
    permutation = torch.tensor([1, 0, 2])
    permuted_initial = initial[permutation]
    permuted_matrix = transition[permutation][:, permutation]
    torch.testing.assert_close(
        absorption_probabilities(initial, transition, (1, 3, 5)),
        absorption_probabilities(permuted_initial, permuted_matrix, (1, 3, 5)),
        atol=1e-12,
        rtol=0,
    )


@pytest.mark.parametrize("invalid_horizon", [-1, True, 1.2])
def test_invalid_horizon_rejected(invalid_horizon):
    initial, transition = known_chain()
    with pytest.raises(ValueError, match="Horizon"):
        absorption_probabilities(initial, transition, (invalid_horizon,))


def test_invalid_chain_and_nonfinite_rejected():
    initial, transition = known_chain()
    with pytest.raises(ValueError, match="Nonfinite"):
        absorption_probabilities(initial, transition.clone().fill_(float("nan")), (1,))
    changed = transition.clone()
    changed[-1] = torch.tensor([0.1, 0.0, 0.9])
    with pytest.raises(ValueError, match="absorbing"):
        absorption_probabilities(initial, changed, (1,))
    with pytest.raises(ValueError, match="Initial distribution"):
        absorption_probabilities(initial[:2], transition, (1,))
