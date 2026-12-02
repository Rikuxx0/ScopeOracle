"""State utilization and survival-conditioned temporal diagnostics."""

import pytest
import torch

from src.models.proposed.diagnostics import (
    gradient_norms,
    latent_diagnostics,
    predicted_next_given_survival,
    temporal_consistency,
)
from src.models.proposed.head import ScopeOracleForecastHead
from src.models.proposed.schema import ScopeOracleConfig


def test_latent_utilization_transition_and_gradient_norms():
    head = ScopeOracleForecastHead(
        ScopeOracleConfig(hidden_dim=4, num_latent_states=2, initialization="uniform")
    )
    hidden = torch.randn(3, 4, requires_grad=True)
    output = head(hidden)
    diagnostics = latent_diagnostics(output["membership"], output["transition_matrix"])
    assert sum(diagnostics["membership_mean"]) == pytest.approx(1.0, abs=1e-6)
    assert sum(diagnostics["top_state_counts"]) == 3
    assert 1 <= diagnostics["effective_state_count"] <= 2
    assert len(diagnostics["row_cosine_similarity"]) == 2
    assert len(diagnostics["per_state_horizon_absorption"]) == 2
    assert diagnostics["nonfinite_values"] == 0
    output["horizon_probabilities"].sum().backward()
    norms = gradient_norms(head)
    assert norms["state_estimator.linear.weight"] > 0
    assert norms["transition.logits"] > 0


def test_survival_conditioned_next_state_and_comparison():
    membership = torch.tensor([[0.75, 0.25]], dtype=torch.float64)
    transition = torch.tensor(
        [[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.0, 0.0, 1.0]], dtype=torch.float64
    )
    predicted = predicted_next_given_survival(membership, transition)
    expected = torch.tensor([[0.5 / 0.85, 0.35 / 0.85]], dtype=torch.float64)
    torch.testing.assert_close(predicted, expected, atol=1e-12, rtol=0)
    same = temporal_consistency(membership, predicted, transition)
    assert same["mean_l1"] == pytest.approx(0, abs=1e-12)
    assert same["mean_js"] == pytest.approx(0, abs=1e-12)
    changed = temporal_consistency(
        membership, torch.tensor([[0.1, 0.9]], dtype=torch.float64), transition
    )
    assert changed["mean_l1"] > 0
    assert changed["mean_js"] > 0
