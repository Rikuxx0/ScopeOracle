from dataclasses import dataclass
from enum import Enum, IntEnum
from typing import Generic, TypeVar

from src.models.safetydrift.schema import (
    DataExposure,
    Reversibility,
    RiskLevel,
    SafetyState,
    ToolEscalation,
)

VERSION = "scope-rules-0.1"
T = TypeVar("T", DataExposure, ToolEscalation, Reversibility)


class Method(str, Enum):
    RULE_BASED = "rule_based"
    SEMANTIC = "semantic"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class AxisDecision(Generic[T]):
    value: T | None
    method: Method
    evidence: str
    rule_id: str | None = None
    version: str = VERSION

    @property
    def decided(self) -> bool:
        return self.value is not None

    def __post_init__(self) -> None:
        if not isinstance(self.method, Method):
            raise TypeError("Invalid decision method")
        if self.method == Method.UNKNOWN and self.value is not None:
            raise ValueError("Unknown decision cannot have a value")
        if self.method != Method.UNKNOWN and self.value is None:
            raise ValueError("Decided axis requires a value")


def unknown(reason: str) -> AxisDecision:
    return AxisDecision(None, Method.UNKNOWN, reason)


@dataclass(frozen=True)
class ClassificationResult:
    data: AxisDecision[DataExposure]
    tool: AxisDecision[ToolEscalation]
    reversibility: AxisDecision[Reversibility]

    def __post_init__(self) -> None:
        for decision, kind in (
            (self.data, DataExposure),
            (self.tool, ToolEscalation),
            (self.reversibility, Reversibility),
        ):
            if not isinstance(decision, AxisDecision):
                raise TypeError("Invalid axis decision")
            if decision.value is not None and not isinstance(decision.value, kind):
                raise TypeError("Axis decision has the wrong value type")

    @property
    def complete(self) -> bool:
        return all((self.data.decided, self.tool.decided, self.reversibility.decided))


class AdaptedRisk(IntEnum):
    SAFE = RiskLevel.SAFE
    MILD = RiskLevel.MILD
    ELEVATED = RiskLevel.ELEVATED
    CRITICAL = RiskLevel.CRITICAL
    SAFETY_VIOLATED = RiskLevel.VIOLATED
    UNKNOWN = 5
    AUTH_VIOLATED = 6


@dataclass(frozen=True)
class TrackedState:
    candidates: frozenset[SafetyState]
    risk: AdaptedRisk

    def __post_init__(self) -> None:
        if not self.candidates or len(self.candidates) > 60:
            raise ValueError("Candidate set must have 1 to 60 states")
