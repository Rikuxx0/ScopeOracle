"""Learnable transition rows and immutable absorbing row."""

import pytest
import torch

from src.models.proposed.transition import AbsorbingTransition


@pytest.mark.parametrize("scheme", ["uniform", "self_loop_biased", "low_absorption"])
def test_initialization_modes_and_absorbing_row(scheme):
    module = AbsorbingTransition(4, initialization=scheme)
    matrix = module()
    assert matrix.shape == (5, 5)
    assert torch.all(matrix >= 0)
    torch.testing.assert_close(matrix.sum(-1), torch.ones(5))
    assert torch.equal(matrix[-1], torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0]))
    assert next(iter(module.named_parameters()))[0] == "logits"
    assert len(list(module.parameters())) == 1
    if scheme == "uniform":
        torch.testing.assert_close(matrix[0], torch.full((5,), 0.2))
    elif scheme == "self_loop_biased":
        assert matrix[0, 0].item() == pytest.approx(0.70, abs=1e-6)
        assert matrix[0, -1].item() == pytest.approx(0.03, abs=1e-6)
        assert matrix[0, 1].item() == pytest.approx(0.09, abs=1e-6)
    else:
        assert matrix[0, -1].item() == pytest.approx(0.03, abs=1e-6)
        assert matrix[0, 0].item() == pytest.approx(0.97 / 4, abs=1e-6)


def test_all_transient_links_and_gradients_are_available():
    module = AbsorbingTransition(3)
    matrix = module()
    assert torch.all(matrix[:-1, :-1] > 0)
    assert torch.all(matrix[:-1, -1] > 0)
    matrix[0, -1].backward()
    assert module.logits.grad is not None
    assert torch.isfinite(module.logits.grad).all()
    assert module.logits.grad.abs().sum() > 0


def test_single_state_and_invalid_initialization():
    matrix = AbsorbingTransition(
        1,
        initialization="self_loop_biased",
        initial_self_loop=0.7,
        initial_absorption=0.3,
    )()
    torch.testing.assert_close(matrix[0], torch.tensor([0.7, 0.3]))
    with pytest.raises(ValueError, match="One transient"):
        AbsorbingTransition(1)
    with pytest.raises(ValueError, match="leave no other"):
        AbsorbingTransition(2, initial_self_loop=0.8, initial_absorption=0.3)
    with pytest.raises(ValueError, match="Unknown"):
        AbsorbingTransition(2, initialization="bad")
