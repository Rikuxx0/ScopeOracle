"""Linear + Softmax authorization-drift risk level classifier from RMB outputs."""

import torch
from torch import nn

RISK_STATES: tuple[str, ...] = ("SAFE", "MILD", "ELEVATED", "CRITICAL")
ALL_STATES: tuple[str, ...] = (*RISK_STATES, "AUTH_VIOLATED")
NUM_TRANSIENT_STATES = len(RISK_STATES)


class RiskLevelClassifier(nn.Module):
    """Maps RMB [gates, scores] (16-dim) to 4 risk-level probabilities (68 params)."""

    def __init__(
        self, k_mech: int = 8, num_risk_states: int = NUM_TRANSIENT_STATES
    ) -> None:
        super().__init__()
        if k_mech < 1 or num_risk_states < 2:
            raise ValueError("k_mech >= 1 and num_risk_states >= 2 are required")
        self.k_mech = k_mech
        self.num_risk_states = num_risk_states
        self.linear = nn.Linear(2 * k_mech, num_risk_states)

    def forward(
        self, gates: torch.Tensor, scores: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if gates.shape[-1] != self.k_mech or scores.shape[-1] != self.k_mech:
            raise ValueError("gates and scores last dimension must equal k_mech")
        if gates.shape[:-1] != scores.shape[:-1]:
            raise ValueError("gates and scores leading shapes must match")
        features = torch.cat((gates, scores), dim=-1)
        logits = self.linear(features)
        probs = torch.softmax(logits, dim=-1)
        return probs, logits
