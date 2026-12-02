"""TRACES Stage-A center and low-rank subspace mechanism bank."""

import torch
from torch import nn
from torch.nn import functional as F

from .schema import RMBConfig


class MechanismDiscovery(nn.Module):
    def __init__(self, config: RMBConfig):
        super().__init__()
        self.config = config
        self.encoder = nn.Sequential(
            nn.LayerNorm(config.input_dim),
            nn.Linear(config.input_dim, config.z_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.z_dim, config.z_dim),
        )
        self.centers = nn.Parameter(torch.randn(config.k_mech, config.z_dim) * 0.02)
        self.subspaces = nn.Parameter(
            torch.randn(config.k_mech, config.z_dim, config.subspace_rank) * 0.02
        )
        self.log_alpha = nn.Parameter(torch.tensor(0.0))
        self.log_beta = nn.Parameter(torch.tensor(0.0))

    def normalized_subspaces(self) -> torch.Tensor:
        return torch.stack(
            [
                torch.linalg.qr(self.subspaces[k], mode="reduced")[0]
                for k in range(self.config.k_mech)
            ],
            dim=0,
        )

    def match(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        unit_subspaces = self.normalized_subspaces()
        center_score = F.normalize(z, dim=-1) @ F.normalize(self.centers, dim=-1).T
        residual = z.unsqueeze(1) - self.centers.unsqueeze(0)
        projection = torch.einsum("bkz,kzr->bkr", residual, unit_subspaces)
        subspace_score = torch.norm(projection, dim=-1)
        scores = (
            F.softplus(self.log_alpha) * center_score
            + F.softplus(self.log_beta) * subspace_score
        )
        return F.softmax(scores, dim=-1), scores, unit_subspaces

    def reconstruct(
        self, z: torch.Tensor, gates: torch.Tensor, unit_subspaces: torch.Tensor
    ) -> torch.Tensor:
        residual = z.unsqueeze(1) - self.centers.unsqueeze(0)
        coefficients = torch.einsum("bkz,kzr->bkr", residual, unit_subspaces)
        each = self.centers.unsqueeze(0) + torch.einsum(
            "bkr,kzr->bkz", coefficients, unit_subspaces
        )
        return (gates.unsqueeze(-1) * each).sum(dim=1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        if x.ndim != 2 or x.shape[1] != self.config.input_dim:
            raise ValueError("RMB input must have shape [batch, input_dim]")
        if not torch.isfinite(x).all():
            raise ValueError("RMB input contains NaN or Inf")
        z = self.encoder(x)
        gates, scores, unit_subspaces = self.match(z)
        return {
            "z": z,
            "gates": gates,
            "scores": scores,
            "recon": self.reconstruct(z, gates, unit_subspaces),
            "U": unit_subspaces,
        }

    def diversity_loss(self) -> torch.Tensor:
        centers = F.normalize(self.centers, dim=-1)
        gram = centers @ centers.T
        eye = torch.eye(self.config.k_mech, device=gram.device)
        center_loss = ((gram - eye) ** 2).mean()
        unit_subspaces = self.normalized_subspaces()
        pairs = [
            ((unit_subspaces[i].T @ unit_subspaces[j]) ** 2).mean()
            for i in range(self.config.k_mech)
            for j in range(i + 1, self.config.k_mech)
        ]
        subspace_loss = (
            torch.stack(pairs).mean() if pairs else center_loss.new_zeros(())
        )
        return center_loss + subspace_loss

    def features(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Stage-B interface: latent code, normalized gates, raw scores."""
        output = self(x)
        return output["z"], output["gates"], output["scores"]
