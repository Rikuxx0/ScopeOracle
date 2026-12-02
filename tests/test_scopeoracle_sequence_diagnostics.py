"""Trajectory-local temporal checks and latent-state permutation diagnostics."""

import pytest
import torch

from src.models.proposed.sequence_diagnostics import (
    align_latent_states,
    sequence_temporal_diagnostics,
)


def test_temporal_pairs_exclude_padding_and_after_violation():
    membership = torch.tensor(
        [[[1.0, 0.0], [0.8, 0.2], [0.5, 0.5]], [[0.0, 1.0], [0.2, 0.8], [0.0, 0.0]]]
    )
    transition = torch.tensor([[0.7, 0.2, 0.1], [0.2, 0.7, 0.1], [0.0, 0.0, 1.0]])
    padding = torch.tensor([[1, 1, 1], [1, 1, 0]], dtype=torch.bool)
    risk = torch.tensor([[1, 1, 0], [1, 1, 0]], dtype=torch.bool)
    result = sequence_temporal_diagnostics(membership, transition, padding, risk)
    assert result["pairs"] == 2
    assert 0 <= result["mean_l1"] <= 2
    assert result["max_l1"] >= result["mean_l1"]
    assert result["mean_js"] >= 0
    assert (
        sequence_temporal_diagnostics(membership[:, :1], transition, padding[:, :1])[
            "pairs"
        ]
        == 0
    )
    with pytest.raises(ValueError):
        sequence_temporal_diagnostics(membership, transition, padding, risk.float())


def test_hungarian_alignment_recovers_exact_permutation_without_changing_forecast():
    a = torch.tensor([[0.9, 0.1, 0.0], [0.05, 0.9, 0.05], [0.05, 0.05, 0.9]])
    p = torch.tensor(
        [
            [0.7, 0.15, 0.1, 0.05],
            [0.1, 0.7, 0.1, 0.1],
            [0.05, 0.15, 0.65, 0.15],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    order = torch.tensor([2, 0, 1, 3])
    b = a[:, order[:3]]
    q = p[order][:, order]
    result = align_latent_states(a, p, b, q)
    assert result["membership_l1_before"] > 0
    assert result["membership_l1_after"] == pytest.approx(0, abs=1e-6)
    assert result["transition_frobenius_after"] == pytest.approx(0, abs=1e-6)
    assert result["forecast_max_abs_difference"] == pytest.approx(0, abs=1e-6)
    assert result["forecast_alignment_invariance_error"] == pytest.approx(0, abs=1e-6)
