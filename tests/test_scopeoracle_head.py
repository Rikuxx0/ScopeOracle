"""Proposed head interface and end-to-end gradients."""

from dataclasses import replace

import pytest
import torch

from experiments.smoke_scopeoracle_head import artificial_data, train_once
from src.models.proposed.head import ScopeOracleForecastHead
from src.models.proposed.losses import forecast_probability_loss
from src.models.proposed.schema import ScopeOracleConfig, load_config
from src.models.traces.rmb.model import MechanismDiscovery
from src.models.traces.rmb.schema import RMBConfig
from src.models.traces.stage_b.model import TracesScopeAuditor
from src.models.traces.stage_b.schema import StageBConfig


def test_default_and_variable_head_shapes():
    default = ScopeOracleForecastHead()
    assert default.config.hidden_dim == 256
    assert default.config.num_latent_states == 4
    output = default(torch.randn(2, 3, 256))
    assert output["membership"].shape == (2, 3, 4)
    assert output["initial_distribution"].shape == (2, 3, 5)
    assert output["transition_matrix"].shape == (5, 5)
    assert output["horizon_probabilities"].shape == (2, 3, 3)
    custom = ScopeOracleForecastHead(
        ScopeOracleConfig(hidden_dim=8, num_latent_states=2, initialization="uniform")
    )
    assert custom(torch.randn(4, 8))["horizon_probabilities"].shape == (4, 3)


def test_config_load_and_invalid_settings(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(
        "hidden_dim: 8\nnum_latent_states: 2\nhorizons: [1, 3, 5]\ninitialization: low_absorption\n"
    )
    assert load_config(path).horizons == (1, 3, 5)
    with pytest.raises(ValueError, match="positive"):
        replace(ScopeOracleConfig(), num_latent_states=0)
    with pytest.raises(ValueError, match="horizons"):
        replace(ScopeOracleConfig(), horizons=(3, 1))


def test_forecast_gradient_reaches_estimator_transition_and_hidden():
    torch.manual_seed(3)
    head = ScopeOracleForecastHead(ScopeOracleConfig(hidden_dim=8, num_latent_states=3))
    hidden = torch.randn(2, 4, 8, requires_grad=True)
    output = head(hidden)
    labels = torch.tensor(
        [
            [[0.0, 0.0, 0.0], [0.0, 1.0, 1.0], [1.0, 1.0, 1.0], [0.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 1.0]],
        ]
    )
    mask = torch.ones_like(labels, dtype=torch.bool)
    loss, count = forecast_probability_loss(
        output["horizon_probabilities"],
        labels,
        mask,
        torch.ones(2, 4, dtype=torch.bool),
    )
    assert count == 24
    loss.backward()
    assert head.state_estimator.linear.weight.grad.abs().sum() > 0
    assert head.transition.logits.grad.abs().sum() > 0
    assert hidden.grad.abs().sum() > 0
    assert all(
        torch.isfinite(gradient).all()
        for gradient in (
            head.state_estimator.linear.weight.grad,
            head.transition.logits.grad,
            hidden.grad,
        )
    )
    assert not isinstance(head.transition.absorbing_row, torch.nn.Parameter)


def test_parameter_counts_from_actual_models():
    rmb = MechanismDiscovery(RMBConfig())
    traces = TracesScopeAuditor(rmb, StageBConfig())
    direct = sum(parameter.numel() for parameter in traces.horizon_heads.parameters())
    proposed = ScopeOracleForecastHead()
    proposed_count = sum(parameter.numel() for parameter in proposed.parameters())
    assert direct == 771
    assert proposed_count == 1048
    backbone = (
        sum(
            parameter.numel()
            for parameter in traces.parameters()
            if parameter.requires_grad
        )
        - direct
    )
    assert backbone + proposed_count == 1_812_760


def test_head_cpu_and_mps_if_available():
    head = ScopeOracleForecastHead(
        ScopeOracleConfig(hidden_dim=8, num_latent_states=2)
    ).to("cpu")
    assert torch.isfinite(head(torch.randn(2, 8))["horizon_probabilities"]).all()
    if torch.backends.mps.is_available():
        head = head.to("mps")
        hidden = torch.randn(2, 8, device="mps", requires_grad=True)
        probabilities = head(hidden)["horizon_probabilities"]
        probabilities.sum().backward()
        assert torch.isfinite(probabilities).all()
        assert torch.isfinite(hidden.grad).all()


@pytest.mark.parametrize(
    "initialization", ["uniform", "self_loop_biased", "low_absorption"]
)
def test_synthetic_forecast_loss_declines_and_both_modules_update(initialization):
    hidden, labels = artificial_data()
    report, _, _, _ = train_once(7, initialization, hidden, labels)
    assert report["last_loss"] < report["first_loss"]
    assert report["estimator_parameter_change_l2"] > 0
    assert report["transition_parameter_change_l2"] > 0
    assert report["nonfinite_values"] == 0
