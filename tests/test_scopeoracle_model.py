"""Causal ScopeOracle/Stage-B integration on artificial features."""

from dataclasses import replace

import pytest
import torch
from traces_helpers import small_configs

from src.models.proposed.losses import forecast_probability_loss
from src.models.proposed.model import backbone_state, initialize_fair_pair
from src.models.proposed.schema import ScopeOracleConfig
from src.models.proposed.transition import AbsorbingTransition
from src.models.traces.rmb.model import MechanismDiscovery


def _pair(seed=7, initialization="asymmetric_self_loop"):
    configs = small_configs()
    stage = configs["stage_b_config"]
    proposed = ScopeOracleConfig(
        hidden_dim=stage.hidden_size, initialization=initialization
    )
    return initialize_fair_pair(
        MechanismDiscovery(configs["rmb_config"]), stage, proposed, seed=seed
    )


def test_fair_fresh_backbone_and_frozen_rmb():
    direct, proposed = _pair()
    assert all(
        torch.equal(value, backbone_state(proposed)[name])
        for name, value in backbone_state(direct).items()
    )
    assert all(not parameter.requires_grad for parameter in proposed.rmb.parameters())
    assert all(
        not parameter.requires_grad
        for parameter in proposed.local_evidence_head.parameters()
    )
    assert all(
        not parameter.requires_grad
        for parameter in proposed.state_risk_head.parameters()
    )
    assert proposed.input_dim == 2 * (4 + 4 + 2 + 2)


def test_forward_probabilities_and_transition_constraints():
    _, model = _pair()
    model.eval()
    x = torch.randn(2, 4, 8)
    mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]], dtype=torch.bool)
    with torch.no_grad():
        result = model(x, mask)
    assert result["g"].shape == (2, 4, 6)
    assert result["z"].shape == (2, 4, 4)
    assert result["membership"].shape == (2, 4, 4)
    assert torch.allclose(result["membership"].sum(-1), torch.ones(2, 4))
    assert torch.equal(result["initial_distribution"][..., -1], torch.zeros(2, 4))
    assert torch.allclose(result["transition_matrix"].sum(-1), torch.ones(5))
    assert torch.equal(
        result["transition_matrix"][-1], torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0])
    )
    assert (
        result["horizon_scores"][..., 1:] >= result["horizon_scores"][..., :-1] - 1e-7
    ).all()
    assert torch.allclose(
        result["horizon_scores"][1, :2],
        model(x[1:2, :2], mask[1:2, :2])["horizon_scores"][0],
        atol=1e-6,
    )


def test_future_nonleakage_prefix_and_incremental_agreement():
    _, model = _pair()
    model.eval()
    x = torch.randn(1, 5, 8)
    mask = torch.ones(1, 5, dtype=torch.bool)
    with torch.no_grad():
        full = model(x, mask)["horizon_scores"]
        changed = x.clone()
        changed[:, 3:] += 100
        assert torch.allclose(
            full[:, :3], model(changed, mask)["horizon_scores"][:, :3], atol=1e-6
        )
        for t in range(1, 6):
            prefix = model(x[:, :t], mask[:, :t])["horizon_scores"][:, -1]
            assert torch.allclose(prefix, full[:, t - 1], atol=1e-6)
        hidden = base = None
        steps = []
        for t in range(5):
            score, membership, hidden, base = model.step(x[:, t], hidden, base)
            assert membership.shape == (1, 4)
            steps.append(score)
        assert torch.allclose(torch.stack(steps, 1), full, atol=1e-6)
        other = torch.randn(1, 3, 8)
        fresh = model(other, torch.ones(1, 3, dtype=torch.bool))["horizon_scores"]
        reset = []
        hidden = base = None
        for t in range(3):
            score, _, hidden, base = model.step(other[:, t], hidden, base)
            reset.append(score)
        assert torch.allclose(torch.stack(reset, 1), fresh, atol=1e-6)


def test_gradients_reach_all_trainable_groups_only():
    _, model = _pair()
    output = model(torch.randn(2, 3, 8), torch.ones(2, 3, dtype=torch.bool))
    labels = torch.tensor([[[0.0, 0.0, 1.0]] * 3, [[1.0, 1.0, 1.0]] * 3])
    loss, _ = forecast_probability_loss(
        output["horizon_scores"],
        labels,
        torch.ones_like(labels, dtype=torch.bool),
        torch.ones(2, 3, dtype=torch.bool),
    )
    loss.backward()
    for module in (
        model.raw_proj,
        model.input_ln,
        model.gru,
        model.forecast_head.state_estimator,
        model.forecast_head.transition,
    ):
        assert any(
            parameter.grad is not None and parameter.grad.norm() > 0
            for parameter in module.parameters()
        )
    assert all(parameter.grad is None for parameter in model.rmb.parameters())
    assert model.forecast_head.transition.absorbing_row.grad is None


def test_asymmetric_initialization_reproducible_and_mean_preserved():
    first = AbsorbingTransition(
        initialization="asymmetric_self_loop", initialization_seed=17
    )
    second = AbsorbingTransition(
        initialization="asymmetric_self_loop", initialization_seed=17
    )
    third = AbsorbingTransition(
        initialization="asymmetric_self_loop", initialization_seed=19
    )
    assert torch.equal(first.logits, second.logits)
    assert not torch.equal(first.logits, third.logits)
    absorption = first()[:-1, -1]
    assert absorption.std() > 0
    assert float(absorption.detach().mean()) == pytest.approx(0.03, abs=1e-7)
    assert torch.allclose(first().sum(-1), torch.ones(5))
    with pytest.raises(ValueError):
        replace(
            ScopeOracleConfig(initialization="asymmetric_self_loop"),
            asymmetry_strength=0.5,
        )


def test_cpu_and_optional_mps():
    for device in ["cpu", "mps"] if torch.backends.mps.is_available() else ["cpu"]:
        _, model = _pair()
        model.to(device)
        output = model(
            torch.zeros(1, 1, 8, device=device),
            torch.ones(1, 1, dtype=torch.bool, device=device),
        )
        assert output["horizon_scores"].device.type == device
