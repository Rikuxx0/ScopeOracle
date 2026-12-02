"""Probability BCE uses the same valid-label normalization as TRACES-Scope."""

import math

import pytest
import torch

from src.models.proposed.losses import forecast_probability_loss


def test_mask_padding_and_binary_cross_entropy_value():
    probabilities = torch.full((1, 2, 3), 0.5, requires_grad=True)
    labels = torch.tensor([[[1.0, 0.0, 1.0], [0.0, 0.0, 0.0]]])
    mask = torch.tensor([[[1, 1, 0], [1, 1, 1]]], dtype=torch.bool)
    loss, count = forecast_probability_loss(
        probabilities, labels, mask, torch.tensor([[1, 0]], dtype=torch.bool)
    )
    assert count == 2
    assert loss.item() == pytest.approx(math.log(2), abs=1e-6)
    loss.backward()
    assert torch.count_nonzero(probabilities.grad[0, 1]) == 0


def test_all_masked_returns_zero_with_valid_gradient():
    probabilities = torch.full((1, 2, 3), 0.4, requires_grad=True)
    loss, count = forecast_probability_loss(
        probabilities,
        torch.zeros_like(probabilities),
        torch.zeros_like(probabilities, dtype=torch.bool),
        torch.ones(1, 2, dtype=torch.bool),
    )
    assert count == 0 and loss.item() == 0
    loss.backward()
    assert torch.count_nonzero(probabilities.grad) == 0


def test_extreme_zero_one_and_near_extremes_remain_finite():
    probabilities = torch.tensor([[[0.0, 1.0, 1e-10]]], requires_grad=True)
    labels = torch.tensor([[[1.0, 0.0, 1.0]]])
    loss, count = forecast_probability_loss(
        probabilities,
        labels,
        torch.ones_like(labels, dtype=torch.bool),
        torch.ones(1, 1, dtype=torch.bool),
    )
    assert count == 3
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(probabilities.grad).all()
    assert probabilities.grad.abs().sum() > 0


def test_positive_weight_and_valid_count_normalization():
    probabilities = torch.full((1, 1, 2), 0.5)
    labels = torch.tensor([[[1.0, 0.0]]])
    mask = torch.ones_like(labels, dtype=torch.bool)
    weighted, count = forecast_probability_loss(
        probabilities,
        labels,
        mask,
        torch.ones(1, 1, dtype=torch.bool),
        pos_weight=torch.tensor([3.0, 1.0]),
    )
    assert count == 2
    assert weighted.item() == pytest.approx(2 * math.log(2), abs=1e-6)


def test_invalid_values_and_masks_rejected():
    probabilities = torch.full((1, 1, 2), 0.5)
    labels = torch.tensor([[[0.0, 1.0]]])
    mask = torch.ones_like(labels, dtype=torch.bool)
    padding = torch.ones(1, 1, dtype=torch.bool)
    with pytest.raises(ValueError, match="invalid"):
        forecast_probability_loss(probabilities.fill_(1.1), labels, mask, padding)
    with pytest.raises(ValueError, match="binary"):
        forecast_probability_loss(
            torch.full_like(probabilities, 0.5), labels.fill_(2), mask, padding
        )
    with pytest.raises(ValueError, match="mask"):
        forecast_probability_loss(
            torch.full_like(probabilities, 0.5), labels, mask.float(), padding
        )
