"""Synthetic-only Phase 9-A numerical and learning experiments."""

import json
import math
import resource
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from src.models.proposed.absorption import (
    absorption_by_matrix_power,
    absorption_by_transient_matrix,
    absorption_probabilities,
)
from src.models.proposed.diagnostics import (
    gradient_norms,
    latent_diagnostics,
    temporal_consistency,
)
from src.models.proposed.head import ScopeOracleForecastHead
from src.models.proposed.losses import forecast_probability_loss
from src.models.proposed.schema import ScopeOracleConfig, load_config
from src.models.traces.rmb.model import MechanismDiscovery
from src.models.traces.rmb.schema import RMBConfig
from src.models.traces.stage_b.model import TracesScopeAuditor
from src.models.traces.stage_b.schema import StageBConfig

ROOT = Path(__file__).resolve().parents[1]


def known_chain() -> dict:
    initial = torch.tensor([0.75, 0.25, 0.0], dtype=torch.float64)
    matrix = torch.tensor(
        [[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.0, 0.0, 1.0]],
        dtype=torch.float64,
    )
    horizons = (0, 1, 3, 5)
    predicted = absorption_probabilities(initial, matrix, horizons)
    reference = [0.0]
    state = [0.75, 0.25, 0.0]
    rows = [[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.0, 0.0, 1.0]]
    for _ in range(5):
        state = [sum(state[i] * rows[i][j] for i in range(3)) for j in range(3)]
        reference.append(state[-1])
    matrix_power = [
        float(absorption_by_matrix_power(initial, matrix, horizon))
        for horizon in horizons
    ]
    transient = [
        float(absorption_by_transient_matrix(initial[:2], matrix, horizon))
        for horizon in horizons
    ]
    expected = [reference[horizon] for horizon in horizons]
    max_error = max(
        abs(actual - truth)
        for method in (predicted.tolist(), matrix_power, transient)
        for actual, truth in zip(method, expected)
    )
    return {
        "horizons": list(horizons),
        "initial": initial.tolist(),
        "transition": matrix.tolist(),
        "reference": expected,
        "iterative": predicted.tolist(),
        "matrix_power": matrix_power,
        "transient_formula": transient,
        "max_abs_error": max_error,
    }


def artificial_data():
    generator = torch.Generator().manual_seed(314)
    noise = torch.randn((128, 8), generator=generator) * 0.25
    hidden = noise
    hidden[:64, 0] += 1.5
    hidden[64:, 0] -= 1.5
    labels = torch.zeros((128, 1, 3))
    # Violation at Event 2 for the first group: H1=0, H3/H5=1.
    labels[:64, 0, 1:] = 1
    return hidden.unsqueeze(1), labels


def train_once(
    seed: int, initialization: str, hidden: torch.Tensor, labels: torch.Tensor
):
    torch.manual_seed(seed)
    config = ScopeOracleConfig(
        hidden_dim=8, num_latent_states=4, initialization=initialization
    )
    model = ScopeOracleForecastHead(config)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
    initial_matrix = model.transition().detach().tolist()
    before_estimator = model.state_estimator.linear.weight.detach().clone()
    before_transition = model.transition.logits.detach().clone()
    inputs = hidden.detach().clone().requires_grad_(True)
    mask = torch.ones_like(labels, dtype=torch.bool)
    padding = torch.ones(hidden.shape[:2], dtype=torch.bool)
    history = []
    initial_gradient_norms = None
    initial_group_score_gap = None
    started = time.perf_counter()
    for _ in range(60):
        optimizer.zero_grad()
        if inputs.grad is not None:
            inputs.grad.zero_()
        output = model(inputs)
        loss, valid = forecast_probability_loss(
            output["horizon_probabilities"],
            labels,
            mask,
            padding,
            epsilon=config.bce_epsilon,
        )
        if valid != 384 or not torch.isfinite(loss):
            raise ValueError("Synthetic training encountered an invalid loss")
        loss.backward()
        if not all(
            parameter.grad is not None and torch.isfinite(parameter.grad).all()
            for parameter in model.parameters()
        ):
            raise ValueError("Synthetic training encountered an invalid gradient")
        norms = gradient_norms(model)
        if initial_gradient_norms is None:
            initial_gradient_norms = norms
            initial_group_score_gap = float(
                (
                    output["horizon_probabilities"][:64].mean((0, 1))
                    - output["horizon_probabilities"][64:].mean((0, 1))
                )
                .abs()
                .max()
                .detach()
            )
        optimizer.step()
        history.append(float(loss.detach()))
    elapsed = time.perf_counter() - started
    with torch.no_grad():
        final = model(hidden)
        memberships = final["membership"]
        scores = final["horizon_probabilities"]
        diagnostics = latent_diagnostics(memberships, final["transition_matrix"])
        next_memberships = model(hidden + 0.1)["membership"]
        consistency = temporal_consistency(
            memberships, next_memberships, final["transition_matrix"]
        )
    report = {
        "seed": seed,
        "initialization": initialization,
        "first_loss": history[0],
        "last_loss": history[-1],
        "loss_history": history,
        "seconds": elapsed,
        "initial_transition": initial_matrix,
        "final_transition": final["transition_matrix"].detach().tolist(),
        "estimator_parameter_change_l2": float(
            (model.state_estimator.linear.weight.detach() - before_estimator).norm()
        ),
        "transition_parameter_change_l2": float(
            (model.transition.logits.detach() - before_transition).norm()
        ),
        "last_gradient_norms": norms,
        "initial_gradient_norms": initial_gradient_norms,
        "initial_group_score_gap": initial_group_score_gap,
        "input_gradient_norm": float(inputs.grad.norm()),
        "high_group_scores": scores[:64].mean((0, 1)).tolist(),
        "low_group_scores": scores[64:].mean((0, 1)).tolist(),
        "latent_diagnostics": diagnostics,
        "temporal_comparison_example": consistency,
        "nonfinite_values": sum(not math.isfinite(value) for value in history),
    }
    return (
        report,
        scores.detach(),
        memberships.detach(),
        final["transition_matrix"].detach(),
    )


def parameter_comparison() -> dict:
    direct_model = TracesScopeAuditor(MechanismDiscovery(RMBConfig()), StageBConfig())
    direct_head = sum(
        parameter.numel() for parameter in direct_model.horizon_heads.parameters()
    )
    common_backbone = (
        sum(
            parameter.numel()
            for parameter in direct_model.parameters()
            if parameter.requires_grad
        )
        - direct_head
    )
    proposal = ScopeOracleForecastHead(
        load_config(ROOT / "configs/proposed/model.yaml")
    )
    proposed_head = sum(parameter.numel() for parameter in proposal.parameters())
    return {
        "traces_direct_head": direct_head,
        "scopeoracle_head": proposed_head,
        "difference": proposed_head - direct_head,
        "common_trainable_backbone": common_backbone,
        "traces_trainable_total": common_backbone + direct_head,
        "scopeoracle_trainable_total": common_backbone + proposed_head,
    }


def head_compute_microbenchmark() -> dict:
    """Forward/backward only on identical artificial GRU outputs; no optimizer."""
    torch.manual_seed(77)
    hidden = torch.randn(128, 1, 256)
    labels = torch.randint(0, 2, (128, 1, 3)).float()
    direct = nn.ModuleList(nn.Linear(256, 1) for _ in range(3))
    proposed = ScopeOracleForecastHead()
    mask = torch.ones_like(labels, dtype=torch.bool)
    padding = torch.ones(128, 1, dtype=torch.bool)
    result = {"batch": 128, "steps": 100}
    for name, module in (("direct", direct), ("proposed", proposed)):
        started = time.perf_counter()
        for _ in range(100):
            module.zero_grad(set_to_none=True)
            if name == "direct":
                logits = torch.cat([head(hidden) for head in module], -1)
                loss = F.binary_cross_entropy_with_logits(logits, labels)
            else:
                forecast = module(hidden)["horizon_probabilities"]
                loss, _ = forecast_probability_loss(forecast, labels, mask, padding)
            loss.backward()
        result[f"{name}_seconds_per_step"] = (time.perf_counter() - started) / 100
    result["note"] = "CPU head-only microbenchmark; no GRU, RMB, or data loading."
    return result


def main() -> None:
    torch.set_num_threads(1)
    hidden, labels = artificial_data()
    known = known_chain()
    default_runs = [
        train_once(seed, "self_loop_biased", hidden, labels) for seed in (7, 17, 29)
    ]
    initialization_runs = {
        "uniform": train_once(7, "uniform", hidden, labels),
        "self_loop_biased": default_runs[0],
        "low_absorption": train_once(7, "low_absorption", hidden, labels),
    }
    seed_differences = []
    for index in range(3):
        for other in range(index + 1, 3):
            first, second = default_runs[index], default_runs[other]
            seed_differences.append(
                {
                    "seeds": [first[0]["seed"], second[0]["seed"]],
                    "prediction_mse": float(((first[1] - second[1]) ** 2).mean()),
                    "membership_mean_l1": float(
                        (first[2].mean((0, 1)) - second[2].mean((0, 1))).abs().sum()
                    ),
                    "transition_frobenius": float((first[3] - second[3]).norm()),
                }
            )
    result = {
        "scope": "synthetic_only_phase9a",
        "known_chain": known,
        "learning": default_runs[0][0],
        "seeds": [run[0] for run in default_runs],
        "seed_differences": seed_differences,
        "initialization_comparison": {
            name: {
                "first_loss": run[0]["first_loss"],
                "last_loss": run[0]["last_loss"],
                "seconds": run[0]["seconds"],
                "initial_transition": run[0]["initial_transition"],
                "final_transition": run[0]["final_transition"],
                "nonfinite_values": run[0]["nonfinite_values"],
            }
            for name, run in initialization_runs.items()
        },
        "parameter_comparison": parameter_comparison(),
        "compute_microbenchmark": head_compute_microbenchmark(),
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "note": "Artificial hidden states and labels only; no ScopeJudge performance claim.",
    }
    output = ROOT / "results/proposed/phase9a_smoke.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(
        json.dumps(
            {
                "known_max_error": known["max_abs_error"],
                "seed_losses": [
                    (run[0]["seed"], run[0]["first_loss"], run[0]["last_loss"])
                    for run in default_runs
                ],
                "initialization_losses": {
                    key: value["last_loss"]
                    for key, value in result["initialization_comparison"].items()
                },
                "parameters": result["parameter_comparison"],
                "peak_rss_bytes": result["peak_rss_bytes"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
