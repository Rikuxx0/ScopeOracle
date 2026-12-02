"""Learnable transient rows with an immutable authorization-violation row."""

import torch
from torch import nn


class AbsorbingTransition(nn.Module):
    def __init__(
        self,
        num_latent_states: int = 4,
        *,
        initialization: str = "self_loop_biased",
        initial_absorption: float = 0.03,
        initial_self_loop: float = 0.70,
        asymmetry_strength: float = 0.005,
        initialization_seed: int = 42,
    ) -> None:
        super().__init__()
        if num_latent_states < 1:
            raise ValueError("At least one transient state is required")
        if initialization not in {
            "uniform",
            "self_loop_biased",
            "low_absorption",
            "asymmetric_self_loop",
        }:
            raise ValueError("Unknown transition initialization")
        if not 0 < initial_absorption < 1 or not 0 < initial_self_loop < 1:
            raise ValueError("Initialization probabilities must lie inside (0, 1)")
        self.num_latent_states = num_latent_states
        if initialization == "uniform":
            probabilities = torch.full(
                (num_latent_states, num_latent_states + 1),
                1 / (num_latent_states + 1),
                dtype=torch.float64,
            )
        elif initialization == "low_absorption":
            probabilities = torch.full(
                (num_latent_states, num_latent_states + 1),
                (1 - initial_absorption) / num_latent_states,
                dtype=torch.float64,
            )
            probabilities[:, -1] = initial_absorption
        else:
            if num_latent_states == 1:
                if initialization == "asymmetric_self_loop":
                    raise ValueError("Asymmetry needs at least two latent states")
                if abs(initial_self_loop + initial_absorption - 1) > 1e-12:
                    raise ValueError(
                        "One transient state needs self-loop + absorption = 1"
                    )
                probabilities = torch.tensor(
                    [[initial_self_loop, initial_absorption]], dtype=torch.float64
                )
            else:
                absorption = torch.full(
                    (num_latent_states,), initial_absorption, dtype=torch.float64
                )
                if initialization == "asymmetric_self_loop":
                    if initialization_seed < 0 or not 0 < asymmetry_strength < min(
                        initial_absorption, 1 - initial_self_loop - initial_absorption
                    ):
                        raise ValueError("Invalid asymmetry strength or seed")
                    generator = torch.Generator().manual_seed(initialization_seed)
                    offsets = torch.rand(
                        num_latent_states, generator=generator, dtype=torch.float64
                    )
                    offsets -= offsets.mean()
                    offsets *= asymmetry_strength / offsets.abs().max()
                    absorption += offsets
                remainder = 1 - initial_self_loop - absorption
                if (remainder <= 0).any():
                    raise ValueError(
                        "Self-loop and absorption leave no other transitions"
                    )
                probabilities = torch.empty(
                    (num_latent_states, num_latent_states + 1), dtype=torch.float64
                )
                probabilities[:, :num_latent_states] = (
                    remainder / (num_latent_states - 1)
                ).unsqueeze(1)
                probabilities[:, -1] = absorption
                probabilities.diagonal()[:num_latent_states] = initial_self_loop
        self.logits = nn.Parameter(probabilities.log().to(torch.float32))
        absorbing = torch.zeros(num_latent_states + 1)
        absorbing[-1] = 1
        self.register_buffer("absorbing_row", absorbing)

    def forward(self) -> torch.Tensor:
        transient = torch.softmax(self.logits, dim=-1)
        return torch.cat((transient, self.absorbing_row.unsqueeze(0)), dim=0)
