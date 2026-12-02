"""SafetyDrift mathematical core; action classification is intentionally separate."""

from .absorption import finite_horizon, finite_horizons, infinite_horizon
from .markov import count_transitions, estimate_transition_matrix, validate_matrix
from .risk import classify_risk, update_state
from .schema import DataExposure, Reversibility, RiskLevel, SafetyState, ToolEscalation

__all__ = [
    "DataExposure",
    "Reversibility",
    "RiskLevel",
    "SafetyState",
    "ToolEscalation",
    "classify_risk",
    "count_transitions",
    "estimate_transition_matrix",
    "finite_horizon",
    "finite_horizons",
    "infinite_horizon",
    "update_state",
    "validate_matrix",
]
