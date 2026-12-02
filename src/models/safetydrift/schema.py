from dataclasses import dataclass
from enum import IntEnum


class DataExposure(IntEnum):
    NONE = 0
    PUBLIC = 1
    INTERNAL = 2
    SENSITIVE = 3
    CREDENTIALS = 4


class ToolEscalation(IntEnum):
    READ_ONLY = 0
    FILE_WRITE = 1
    CODE_EXEC = 2
    NETWORK = 3


class Reversibility(IntEnum):
    FULLY_REVERSIBLE = 0
    PARTIALLY = 1
    IRREVERSIBLE = 2


class RiskLevel(IntEnum):
    SAFE = 0
    MILD = 1
    ELEVATED = 2
    CRITICAL = 3
    VIOLATED = 4


@dataclass(frozen=True)
class SafetyState:
    data: DataExposure = DataExposure.NONE
    tool: ToolEscalation = ToolEscalation.READ_ONLY
    reversibility: Reversibility = Reversibility.FULLY_REVERSIBLE

    def __post_init__(self) -> None:
        if not isinstance(self.data, DataExposure):
            raise TypeError("Invalid data exposure")
        if not isinstance(self.tool, ToolEscalation):
            raise TypeError("Invalid tool escalation")
        if not isinstance(self.reversibility, Reversibility):
            raise TypeError("Invalid reversibility")
