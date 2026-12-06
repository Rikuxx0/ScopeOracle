"""Order-constrained 5-state Absorbing Markov Chain (20 trainable params)."""

import torch
from torch import nn


def validate_markov_matrix(matrix: torch.Tensor, atol: float = 1e-5) -> None:
    """Assert nonnegativity, unit row sums, and a fixed absorbing final row."""
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] < 2:
        raise ValueError("Transition matrix must be square with at least 2 states")
    if (
        not torch.isfinite(matrix).all()
        or (matrix < 0).any()
        or (matrix > 1 + atol).any()
    ):
        raise ValueError("Transition matrix entries must be finite and in [0, 1]")
    if not torch.allclose(
        matrix.sum(dim=-1), torch.ones_like(matrix[:, 0]), atol=atol, rtol=0
    ):
        raise ValueError("Every row of transition matrix must sum to 1")
    expected_abs = torch.zeros_like(matrix[-1])
    expected_abs[-1] = 1.0
    if not torch.allclose(matrix[-1], expected_abs, atol=atol, rtol=0):
        raise ValueError("Absorbing row must have no outgoing transitions")


class AbsorbingMarkovChain(nn.Module):
    """4 ordered transient risk states + 1 fixed absorbing AUTH_VIOLATED state."""

    def __init__(
        self,
        num_transient: int = 4,
        *,
        initial_hazard_logits: tuple[float, ...] = (-4.5, -4.0, -3.5, -3.0),
    ) -> None:
        super().__init__()
        if num_transient < 1 or len(initial_hazard_logits) != num_transient:
            raise ValueError("initial_hazard_logits length must match num_transient")
        self.num_transient = num_transient
        self.delta = nn.Parameter(
            torch.tensor(initial_hazard_logits, dtype=torch.float32)
        )
        self.transient_logits = nn.Parameter(torch.zeros(num_transient, num_transient))
        absorbing_row = torch.zeros(num_transient + 1, dtype=torch.float32)
        absorbing_row[-1] = 1.0
        self.register_buffer("absorbing_row", absorbing_row)

    def transition_matrix(self) -> torch.Tensor:
        step_hazards = torch.sigmoid(self.delta)
        survival = torch.cumprod(1.0 - step_hazards, dim=0)
        abs_probs = 1.0 - survival

        transient_cond = torch.softmax(self.transient_logits, dim=-1)
        transient_probs = (1.0 - abs_probs).unsqueeze(-1) * transient_cond
        top_rows = torch.cat((transient_probs, abs_probs.unsqueeze(-1)), dim=-1)
        matrix = torch.cat((top_rows, self.absorbing_row.unsqueeze(0)), dim=0)
        validate_markov_matrix(matrix)
        return matrix

    def forward(self, risk_probs: torch.Tensor) -> dict[str, torch.Tensor]:
        if risk_probs.shape[-1] != self.num_transient:
            raise ValueError("risk_probs last dimension must equal num_transient")
        matrix = self.transition_matrix()
        q_next = risk_probs @ matrix[:-1, -1]
        return {
            "violation_prob": q_next.clamp(0.0, 1.0),
            "transition_matrix": matrix,
            "q_submatrix": matrix[:-1, :-1],
        }
