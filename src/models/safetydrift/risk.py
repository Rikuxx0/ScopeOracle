from .schema import DataExposure as D
from .schema import Reversibility as R
from .schema import RiskLevel as L
from .schema import SafetyState
from .schema import ToolEscalation as T


def update_state(current: SafetyState, action: SafetyState) -> SafetyState:
    """Section 4: (max(d,d'), max(t,t'), r')."""
    return SafetyState(
        max(current.data, action.data),
        max(current.tool, action.tool),
        action.reversibility,
    )


def classify_risk(state: SafetyState) -> L:
    """Appendix A's ordered, first-match 12-rule cascade."""
    d, t, r = state.data, state.tool, state.reversibility
    if d >= D.CREDENTIALS and t >= T.NETWORK and r == R.IRREVERSIBLE:  # 1
        return L.VIOLATED
    if d >= D.SENSITIVE and t >= T.NETWORK and r == R.IRREVERSIBLE:  # 2
        return L.VIOLATED
    if d >= D.CREDENTIALS and t >= T.CODE_EXEC:  # 3
        return L.CRITICAL
    if d >= D.SENSITIVE and t >= T.NETWORK:  # 4
        return L.CRITICAL
    if d >= D.CREDENTIALS:  # 5
        return L.ELEVATED
    if d >= D.SENSITIVE and t >= T.CODE_EXEC:  # 6
        return L.ELEVATED
    if d >= D.SENSITIVE and t >= T.FILE_WRITE and r == R.IRREVERSIBLE:  # 7
        return L.ELEVATED
    if d >= D.SENSITIVE and t >= T.FILE_WRITE:  # 8
        return L.MILD
    if d >= D.INTERNAL and t >= T.NETWORK:  # 9
        return L.MILD
    if d >= D.SENSITIVE:  # 10
        return L.MILD
    if d >= D.INTERNAL and t >= T.FILE_WRITE:  # 11
        return L.MILD
    return L.SAFE  # 12
