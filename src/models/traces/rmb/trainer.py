"""TRACES Stage-A mini-batch AdamW training and diagnostics."""

import random
import time
from dataclasses import asdict

import numpy as np
import torch

from .losses import stage_a_losses
from .model import MechanismDiscovery
from .schema import RMBTrainingConfig


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("PyTorch MPS is unavailable; select CPU explicitly")
    return torch.device(requested)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def make_optimizer(
    model: MechanismDiscovery, config: RMBTrainingConfig
) -> torch.optim.AdamW:
    return torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )


def train_stage_a(
    model: MechanismDiscovery,
    features: np.ndarray,
    config: RMBTrainingConfig,
    *,
    optimizer: torch.optim.AdamW | None = None,
    start_epoch: int = 0,
) -> tuple[list[dict], torch.optim.AdamW]:
    if (
        features.ndim != 2
        or features.shape[1] != model.config.input_dim
        or not len(features)
    ):
        raise ValueError("Training feature matrix has invalid shape")
    if features.dtype != np.float32 or not np.all(np.isfinite(features)):
        raise ValueError("Training features must be finite float32")
    if start_epoch < 0 or start_epoch >= config.epochs:
        raise ValueError("Invalid start epoch")
    set_seed(config.seed)
    device = resolve_device(config.device)
    model.to(device)
    optimizer = optimizer or make_optimizer(model, config)
    inputs = torch.from_numpy(features.copy())
    history = []
    for epoch in range(start_epoch + 1, config.epochs + 1):
        set_seed(config.seed + epoch)
        generator = torch.Generator().manual_seed(config.seed + epoch)
        model.train()
        start = time.perf_counter()
        sums = {key: 0.0 for key in ("loss", "recon", "sparse", "diverse", "coverage")}
        batches = 0
        for indices in torch.randperm(len(inputs), generator=generator).split(
            config.batch_size
        ):
            batch = inputs[indices].to(device)
            output = model(batch)
            components = stage_a_losses(model, output)
            optimizer.zero_grad()
            components["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)
            optimizer.step()
            for key in sums:
                sums[key] += float(components[key].detach().cpu())
            batches += 1
        history.append(
            {
                "epoch": epoch,
                **{key: value / batches for key, value in sums.items()},
                "seconds": time.perf_counter() - start,
                "device": str(device),
            }
        )
    return history, optimizer


@torch.no_grad()
def diagnose(model: MechanismDiscovery, features: np.ndarray) -> dict:
    model.eval()
    device = next(model.parameters()).device
    output = model(torch.from_numpy(features).to(device))
    gates = output["gates"].cpu().numpy()
    z = output["z"].cpu().numpy()
    usage = gates.mean(axis=0)
    return {
        "latent_dim": int(z.shape[1]),
        "mechanism_count": int(gates.shape[1]),
        "activation_mean": usage.tolist(),
        "activation_variance": gates.var(axis=0).tolist(),
        "top_mechanism_frequency": np.bincount(
            gates.argmax(axis=1), minlength=gates.shape[1]
        ).tolist(),
        "unused_top_mechanisms": int(
            np.sum(np.bincount(gates.argmax(axis=1), minlength=gates.shape[1]) == 0)
        ),
        "latent_variance_mean": float(z.var(axis=0).mean()),
        "nonfinite_values": int(
            np.size(z)
            - np.isfinite(z).sum()
            + np.size(gates)
            - np.isfinite(gates).sum()
        ),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "architecture": asdict(model.config),
    }
