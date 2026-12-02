"""Artificial comparison of unobserved SafetyDrift transition-row choices."""

import json

import numpy as np

from experiments.run_safetydrift import ROOT
from src.models.safetydrift.classifier.schema import AdaptedRisk
from src.models.safetydrift.scope_markov import (
    AUTH,
    N_STATES,
    estimate_transition_matrix,
    finite_horizon,
    self_loop_rows,
    validate_matrix,
)


def compare_unobserved() -> dict:
    counts = np.zeros((N_STATES, N_STATES), dtype=np.int64)
    safe = int(AdaptedRisk.SAFE)
    mild = int(AdaptedRisk.MILD)
    counts[safe, safe] = 8
    counts[safe, AUTH] = 2
    base = estimate_transition_matrix(counts)
    pooled = base.copy()
    pooled[mild] = counts[:AUTH].sum(0) / counts[:AUTH].sum()
    laplace = base.copy()
    laplace[mild] = np.full(N_STATES, 1 / N_STATES)
    options = {
        "existing_self_loop": base,
        "training_pooled_fallback": validate_matrix(pooled),
        "symmetric_dirichlet_alpha_1_unobserved_row": validate_matrix(laplace),
    }
    report = {
        "scope": "artificial_counts_only",
        "unobserved_state": AdaptedRisk.MILD.name,
        "artificial_observed_counts": {"safe_to_safe": 8, "safe_to_auth_violated": 2},
        "options": {},
    }
    for name, matrix in options.items():
        report["options"][name] = {
            "unobserved_row": matrix[mild].tolist(),
            "horizon_absorption": {
                str(h): finite_horizon(matrix, AdaptedRisk.MILD, h) for h in (1, 3, 5)
            },
            "formal_self_loop_rows": [state.name for state in self_loop_rows(matrix)],
            "evaluation_coverage": 1.0,
        }
    report["options"]["abstain"] = {
        "unobserved_row": None,
        "horizon_absorption": {str(h): None for h in (1, 3, 5)},
        "evaluation_coverage": 0.0,
        "additional_assumption": "Evaluation must define how abstentions count; dropping them changes the target population.",
    }
    report["interpretation"] = {
        "existing_self_loop": "No data-driven outgoing risk and an extra formal absorbing state; predicts zero from the unobserved state.",
        "training_pooled_fallback": "Assumes the state follows the aggregate observed Training transition distribution.",
        "symmetric_dirichlet_alpha_1_unobserved_row": "Uniform prior over all seven destinations, including authorization violation; prior is not learned from this state.",
        "abstain": "Avoids a fabricated row but reduces coverage and requires a prespecified evaluation policy.",
    }
    return report


def main():
    result = compare_unobserved()
    output = ROOT / "results/audit/unobserved_transition_options.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(result["options"], indent=2))


if __name__ == "__main__":
    main()
