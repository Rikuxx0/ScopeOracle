"""TRACES Stage-A reconstruction, entropy, diversity, and coverage losses."""

import torch
from torch.nn import functional as F

from .model import MechanismDiscovery


def gate_entropy_loss(gates: torch.Tensor, eps: float) -> torch.Tensor:
    return -(gates * torch.log(gates + eps)).sum(dim=-1).mean()


def coverage_loss(gates: torch.Tensor, eps: float) -> torch.Tensor:
    return -torch.log(gates.mean(dim=0) + eps).mean()


def stage_a_losses(
    model: MechanismDiscovery, output: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    config = model.config
    components = {
        "recon": F.mse_loss(output["recon"], output["z"]),
        "sparse": gate_entropy_loss(output["gates"], config.eps),
        "diverse": model.diversity_loss(),
        "coverage": coverage_loss(output["gates"], config.eps),
    }
    components["loss"] = (
        config.lambda_recon * components["recon"]
        + config.lambda_sparse * components["sparse"]
        + config.lambda_diverse * components["diverse"]
        + config.lambda_coverage * components["coverage"]
    )
    if not all(torch.isfinite(value).item() for value in components.values()):
        raise ValueError("Stage-A loss contains NaN or Inf")
    return components
