"""ScopeOracle Phase 9-A proposal settings; latent states are unnamed."""

import math
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class ScopeOracleConfig:
    hidden_dim: int = 256
    num_latent_states: int = 4
    horizons: tuple[int, ...] = (1, 3, 5)
    initialization: str = "self_loop_biased"
    initial_absorption: float = 0.03
    initial_self_loop: float = 0.70
    asymmetry_strength: float = 0.005
    initialization_seed: int = 42
    bce_epsilon: float = 1e-7

    def __post_init__(self) -> None:
        if self.hidden_dim < 1 or self.num_latent_states < 1:
            raise ValueError("Hidden dimension and latent state count must be positive")
        if (
            not self.horizons
            or any(type(h) is not int or h < 1 for h in self.horizons)
            or tuple(sorted(set(self.horizons))) != self.horizons
        ):
            raise ValueError("Forecast horizons must be positive, unique, and sorted")
        if self.initialization not in {
            "uniform",
            "self_loop_biased",
            "low_absorption",
            "asymmetric_self_loop",
        }:
            raise ValueError("Unknown transition initialization")
        if not all(
            math.isfinite(value)
            for value in (
                self.initial_absorption,
                self.initial_self_loop,
                self.bce_epsilon,
                self.asymmetry_strength,
            )
        ):
            raise ValueError("Initialization and BCE epsilon must be finite")
        if not 0 < self.initial_absorption < 1:
            raise ValueError("Initial absorption must lie strictly inside (0, 1)")
        if not 0 < self.initial_self_loop < 1:
            raise ValueError("Initial self-loop must lie strictly inside (0, 1)")
        if not 0 < self.bce_epsilon < 0.5:
            raise ValueError("BCE epsilon must lie inside (0, 0.5)")
        if self.initialization_seed < 0 or not 0 < self.asymmetry_strength < 1:
            raise ValueError("Invalid asymmetry strength or initialization seed")
        if self.initialization in {"self_loop_biased", "asymmetric_self_loop"}:
            total = self.initial_self_loop + self.initial_absorption
            if self.num_latent_states == 1 and not math.isclose(
                total, 1.0, abs_tol=1e-12
            ):
                raise ValueError(
                    "One transient state requires self-loop + absorption = 1"
                )
            if self.num_latent_states > 1 and total >= 1:
                raise ValueError("Self-loop and absorption leave no other transitions")
        if self.initialization == "asymmetric_self_loop" and (
            self.num_latent_states < 2
            or self.asymmetry_strength
            >= min(
                self.initial_absorption,
                1 - self.initial_self_loop - self.initial_absorption,
            )
        ):
            raise ValueError("Asymmetry exceeds feasible absorption range")


def load_config(path: str | Path) -> ScopeOracleConfig:
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError("ScopeOracle config must be a mapping")
    payload["horizons"] = tuple(payload["horizons"])
    return ScopeOracleConfig(**payload)
