"""Latent memberships deliberately carry no named risk semantics."""

import pytest
import torch

from src.models.proposed.state_estimator import LatentStateEstimator


@pytest.mark.parametrize("k", [1, 2, 4, 7])
def test_variable_state_count_and_exact_absorbing_zero(k):
    estimator = LatentStateEstimator(8, k)
    for hidden in (torch.randn(3, 8), torch.randn(2, 5, 8)):
        membership, initial = estimator(hidden)
        assert membership.shape == (*hidden.shape[:-1], k)
        assert initial.shape == (*hidden.shape[:-1], k + 1)
        assert torch.all(membership >= 0)
        torch.testing.assert_close(
            membership.sum(-1), torch.ones_like(membership[..., 0])
        )
        assert torch.equal(initial[..., -1], torch.zeros_like(initial[..., -1]))


def test_state_estimator_backpropagates_to_hidden_and_linear():
    estimator = LatentStateEstimator(5, 3)
    hidden = torch.randn(4, 5, requires_grad=True)
    membership, _ = estimator(hidden)
    membership[:, 0].sum().backward()
    assert hidden.grad is not None and torch.isfinite(hidden.grad).all()
    assert estimator.linear.weight.grad is not None
    assert estimator.linear.weight.grad.abs().sum() > 0


def test_state_estimator_rejects_invalid_inputs():
    estimator = LatentStateEstimator(5, 3)
    with pytest.raises(ValueError, match="dimension"):
        estimator(torch.randn(2, 4))
    with pytest.raises(ValueError, match="finite"):
        estimator(torch.full((2, 5), float("nan")))
    with pytest.raises(ValueError):
        LatentStateEstimator(0, 4)
